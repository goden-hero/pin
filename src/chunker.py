"""Break Markdown at page, slide, paragraph and sentence boundaries."""
from dataclasses import dataclass
import re

from .loader import Note

MARKER = re.compile(r"<!--\s*(page|slide):\s*(\d+)\s*-->", re.I)
ORIGINAL = re.compile(r"!\[Original (?:page|slide) \d+\]\(\.\./assets/((?:page|slide)_[a-f0-9]+\.png)\)", re.I)
OCR = re.compile(r"\*\*OCR[^\n]*\*\*\s*```text\s*(.*?)```", re.S)
NOISE = re.compile(r"^(?:slide \d+|recap of previous lecture|lecture discussion|"
                   r"resources and tasks to be completed|school of computer science and engineering|"
                   r"ay: ?\d{4}[-–]\d{4}|associate professor|outline|thank you[!.]?)$", re.I)
MAX_CHARS = 1250


@dataclass(frozen=True)
class Passage:
    heading: str
    location: str
    text: str
    images: tuple[str, ...]
    start: int = 0

    def for_embedding(self, title):
        return "search_document: " + "\n".join(x for x in (title, self.heading, self.text) if x)


def clean(text, title, converted):
    text = re.sub(r"^ *> ?", "", text, flags=re.M) if converted else text
    text = re.sub(r"!\[[^\]\n]*\]\([^\n)]*\)", "", text)
    text = re.sub(r"</?(?:span|div|strong|em|sup|sub|br)\b[^>]*>", "", text, flags=re.I)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = text.replace("\xad", "").replace("\\.", ".").replace("**", "")
    blocks = []
    code = False
    for line in text.splitlines():
        line = line.rstrip()
        if line.lstrip().startswith(("```", "~~~")):
            code = not code
            continue
        if code:
            blocks.append(line)
            continue
        line = re.sub(r"\s+", " ", line).strip()
        plain = line.lstrip("# ")
        if line == f"# {title}" or (converted and NOISE.fullmatch(plain)):
            continue
        blocks.append(line)
    return "\n".join(blocks).strip()


def split_ranges(text):
    """Preserve short sections and repeat up to one sentence across long splits."""
    offset = 0
    while len(text) > MAX_CHARS:
        window = text[:MAX_CHARS]
        cut = next((n + 1 for delim in ("\n\n", "\n", ". ", "? ", " ")
                    if (n := window.rfind(delim)) > MAX_CHARS * .62), MAX_CHARS)
        part = text[:cut].strip()
        yield offset, part
        start = max(part.rfind(". ", 0, len(part) - 2), part.rfind("\n", 0, len(part) - 2))
        remainder = text[start + 1 if start > cut - 155 else cut:].lstrip()
        offset += len(text) - len(remainder)
        text = remainder
    if text:
        yield offset, text


@dataclass(frozen=True)
class Section:
    kind: str
    number: str
    text: str
    images: tuple[str, ...]
    start: int


def sections(note: Note):
    """A single copy of each page or slide, shared by indexing and reading."""
    parts = MARKER.split(note.body)
    offset = 0
    for marker, number, raw in [("", "", parts[0]), *zip(parts[1::3], parts[2::3], parts[3::3])]:
        text = clean(OCR.sub("", raw), note.title, bool(note.document_id))
        if len(text) < 100:
            text = clean(OCR.sub(r"\1", raw), note.title, bool(note.document_id))
        if number:
            text = re.sub(rf"\n{number}$", "", text).strip()
        if text or number:
            yield Section(marker, number, text, tuple(ORIGINAL.findall(raw)), offset)
        if text:
            offset += len(text) + 2


def chunks(note: Note):
    return chunk_sections(sections(note))


def chunk_sections(pages):
    pending = ""
    start = 0
    first = last = kind = ""
    images = []
    heading = ""

    def emit():
        loc = f"{kind.title()} {first}" if first else ""
        if last != first:
            loc += f"–{last}"
        heads = re.findall(r"^#{1,6}\s+(.+)", pending, re.M)
        label = next((h for h in heads if not re.fullmatch(r"Lecture [\d. ]+", h, re.I)), heading)
        return Passage(label[:120], loc, pending, tuple(images), start)

    for page in pages:
        marker, number = page.kind, page.number
        for local, paragraph in split_ranges(page.text):
            if pending and (len(pending) + len(paragraph) + 2 > MAX_CHARS or kind != marker
                            or len(images) >= 5 or len(pending) >= 650):
                passage = emit()
                yield passage
                heading = passage.heading if not marker or last == number else ""
                pending, images = "", []
            if not pending:
                first, kind = number, marker
                start = page.start + local
            last = number
            pending = (pending + "\n\n" + paragraph).strip()
            images.extend(img for img in page.images if img not in images)
    if pending:
        yield emit()
