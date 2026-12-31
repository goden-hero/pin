"""Render a complete, read-only lecture, anchored to the exact indexed occurrence."""
from dataclasses import dataclass
from html import escape
from itertools import islice
from pathlib import Path
import re

from .chunker import Section, chunk_sections, sections
from .database import connect
from .ingest import FORMAT
from .loader import Note, load


class StaleNote(ValueError):
    """The index or source changed after the citation was created."""


@dataclass(frozen=True)
class Lecture:
    note: Note
    subject: str
    pages: tuple[Section, ...]
    start: int
    end: int

    @property
    def text(self):
        """Canonical reader text, with the same separators used for page offsets."""
        return "\n\n".join(page.text for page in self.pages if page.text)


def read_lecture(db_path, key, start=0, end=None):
    # Never take a file name from the URL. Use the ordinal to resolve repeated passages.
    with connect(db_path) as db:
        row = db.execute("""
            SELECT d.*, c.body, (SELECT COUNT(*) FROM chunks x
                    WHERE x.doc=c.doc AND x.id<c.id) AS ordinal
            FROM chunks c JOIN documents d ON c.doc=d.id WHERE c.id=?
        """, (key,)).fetchone()
    if row is None:
        raise StaleNote()
    path = Path(row["path"])
    if not path.is_file() or path.resolve() != path:
        raise StaleNote()
    stat = path.stat()
    if row["stamp"] != f"{FORMAT}:{stat.st_mtime_ns}:{stat.st_size}":
        raise StaleNote()
    metadata = {k: row[k] for k in ("title", "unit", "collection", "document_id", "sha256")}
    metadata["original_path"] = row["original"]
    note = load(path, metadata)
    pages = tuple(sections(note))
    passage = next(islice(chunk_sections(pages), row["ordinal"], None), None)
    if passage is None or passage.text != row["body"]:
        raise StaleNote()
    if end is None:
        end = len(passage.text)
    if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end <= start:
        raise ValueError("Invalid passage range.")
    absolute_start, absolute_end = passage.start + start, passage.start + end
    if absolute_end > max(page.start + len(page.text) for page in pages if page.text):
        raise ValueError("Invalid passage range.")
    return Lecture(note, row["subject"], pages, absolute_start, absolute_end)


def indexed_offsets(db, key, pages, text):
    """Map actual chunk IDs to verified positions, including overlaps and repeats."""
    rows = db.execute("""SELECT id,body FROM chunks
        WHERE doc=(SELECT doc FROM chunks WHERE id=?) ORDER BY id""", (key,))
    offsets = {}
    for chunk in chunk_sections(pages):
        row = next(rows, None)
        if row is None or row["body"] != chunk.text or not text.startswith(chunk.text, chunk.start):
            raise StaleNote("Note changed. Refresh the library and ask again.")
        offsets[row["id"]] = chunk.start
    if next(rows, None) is not None or key not in offsets:
        raise StaleNote("Note changed. Refresh the library and ask again.")
    return offsets


def scan(db_path, key, page_index):
    lecture = read_lecture(db_path, key)
    if not 0 <= page_index < len(lecture.pages):
        return None
    page = lecture.pages[page_index]
    if not page.images:
        return None
    # Section.images contains only converter-generated page/slide PNG names.
    assets = lecture.note.path.parent.parent / "assets"
    image = assets / page.images[0]
    if image.is_file() and image.resolve() == image:
        return image.read_bytes()
    return None


def render(lecture, key):
    """Escape source text, creating only the reader's own HTML elements and links."""
    note = lecture.note
    nav, body = [], []
    marked = False
    heading_id = 0

    def highlight(text, pos):
        nonlocal marked
        lo, hi = max(0, lecture.start - pos), min(len(text), lecture.end - pos)
        if hi <= lo or not text[lo:hi].strip():
            return escape(text)
        anchor = '' if marked else ' id="evidence"'
        marked = True
        return (escape(text[:lo]) + f'<mark{anchor}>' + escape(text[lo:hi])
                + '</mark>' + escape(text[hi:]))

    def entry(anchor, title):
        nav.append(f'<a href="#{anchor}">{escape(title)}</a>')

    metadata = " · ".join(x for x in (lecture.subject, f"Unit {note.unit}" if note.unit else "",
                                        note.collection) if x)
    for index, page in enumerate(lecture.pages):
        anchor = f"page-{index}"
        body.append(f'<section id="{anchor}">')
        if page.number:
            label = f"{page.kind.title()} {page.number}"
            title = re.search(r"^#{1,6} +(.+)", page.text, re.M)
            entry(anchor, label + (" · " + title[1][:58] if title else ""))
            body.append(f'<div class="page"><span>{escape(label)}</span>')
            if page.images:
                body.append(f'<a href="/api/scan/{key}/{index}">Open original</a>')
            body.append('</div>')
        pos = page.start
        table = False
        for line in page.text.splitlines(keepends=True):
            text = line.rstrip("\n")
            heading = re.match(r"^(#{1,6}) +(.+)", text)
            is_row = text.startswith("|") and text.endswith("|") and text.count("|") >= 3
            if table and not is_row:
                body.append("</table></div>")
                table = False
            if is_row:
                if not table:
                    body.append('<div class="table"><table>')
                    table = True
                if not re.fullmatch(r"[|\s:\-]+", text):
                    cells = []
                    for match in re.finditer(r"\|([^|]*)(?=\|)", text):
                        offset = pos + match.start(1)
                        cells.append(f'<td data-pos="{offset}">{highlight(match[1], offset)}</td>')
                    body.append("<tr>" + "".join(cells) + "</tr>")
            elif heading:
                level = min(4, max(2, len(heading[1])))
                anchor = f"heading-{heading_id}"
                heading_id += 1
                if not page.number:
                    entry(anchor, heading[2][:90])
                title = highlight(heading[2], pos + heading.start(2))
                body.append(f'<h{level} id="{anchor}" data-pos="{pos + heading.start(2)}">{title}</h{level}>')
            elif text:
                css = ' class="mono"' if text.startswith(("    ", "\t", "|")) else ""
                body.append(f'<p{css} data-pos="{pos}">{highlight(text, pos)}</p>')
            else:
                body.append('<div class="gap"></div>')
            pos += len(line)
        if table:
            body.append("</table></div>")
        body.append("</section>")
    if not marked:
        raise ValueError("No visible passage in this range.")
    title = escape(note.title)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · pin</title><link rel="stylesheet" href="/reader.css">
<link rel="icon" href="/pin.svg"><script defer src="/reader.js"></script></head>
<body>
<header><a class="brand" href="/">pin</a><span>{title}</span>
<a class="jump" href="#evidence">Jump to highlight</a></header>
<div class="layout">
<aside><details open><summary>Contents</summary>
<nav aria-label="Lecture contents"><a href="#top">Beginning</a>
{''.join(nav)}<a href="#markdown">Source text</a></nav></details></aside>
<main id="top"><div class="metadata">{escape(metadata)}</div>
<h1>{title}</h1><div class="filename">{escape(note.original)}</div>
<article data-start="{lecture.start}" data-end="{lecture.end}">{''.join(body)}</article>
<details id="markdown"><summary>Full source text</summary><pre>{escape(note.body)}</pre></details>
</main></div></body></html>"""
