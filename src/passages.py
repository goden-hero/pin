"""Shared, offset-preserving extraction for retrieval and answer selection."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Evidence:
    source: int
    start: int
    end: int
    text: str
    header: str = ""
    section: str = ""
    summary: str = ""
    paragraph: int = 0
    also: tuple["Evidence", ...] = ()


def table_header(text, start, row):
    """Recover column labels only from the same Markdown table as the cited row."""
    if not (row.startswith("|") and row.endswith("|") and row.count("|") >= 3):
        return ""
    lines = text[:start].splitlines()
    while lines and lines[-1].startswith("|"):
        divider = lines.pop()
        if lines and re.fullmatch(r"\|[ :|\-]+\|", divider):
            header = lines[-1]
            if header.startswith("|") and header.endswith("|") and header.count("|") == row.count("|"):
                return header
            break
    return ""


def paragraphs(text):
    """Rejoin wrapped PDF lines without changing a single character or reader offset."""
    start = end = 0
    for line in re.finditer(r"\S[^\n]*(?:\n(?!\n)[^\n]+)*", text):
        if end and text[end - 1] == ":" and line[0].startswith(("- ", "• ", "* ")):
            end = line.end()
            continue
        if (end and text[end - 1] not in ".!?;:|" and text[start] != "#"
                and end - start >= 35 and (line[0][0].islower() or
                    (re.search(r"\b[A-Z]{2,}$", text[start:end]) and re.match(r"[A-Z]{2,} \w", line[0])))):
            end = line.end()
            continue
        if end:
            yield start, text[start:end]
        start, end = line.span()
    if end:
        yield start, text[start:end]


def spans(text):
    """Yield complete lines or sentences. Keep short lines and formulas with their context."""
    for start, value in paragraphs(text):
        if value.startswith("|") and all(line.startswith("|") for line in value.splitlines()):
            # Keep both sides of a comparison together, even for multi-sentence cells.
            header = re.match(r"\|[^\n]+\n\|[ |:-]+(?:\n|$)", value)
            for row in re.finditer(r"(?m)^\|[^\n]+", value):
                if header and row.start() < header.end():
                    continue
                if any(c.isalnum() for c in row[0]):
                    yield start + row.start(), start + row.end()
            continue
        numbered = list(re.finditer(r"(?im)^(?:step [1-9]\d*\b|[1-9]\d*[.)](?!\d))", value))
        if numbered and numbered[0].start() == 0:
            # A compact numbered list should keep one reader link per step.
            ends = [m.start() for m in numbered[1:]] + [len(value)]
            for item, end in zip(numbered, ends):
                yield start + item.start(), start + item.start() + len(value[item.start():end].rstrip())
            continue
        heading = re.match(r"^#{1,6}[ \t]+([^\n]+)(?:\n|$)", value)
        if heading:
            # Some converted notes mark whole paragraphs as Markdown headings.
            skip = (heading.start(1) if len(heading[1]) >= 40 and re.search(r"[.!?](?: |$)", heading[1])
                    else heading.end())
            start += skip
            value = value[skip:]
        if not value:
            continue
        if re.search(r":\n+(?:[-•*] )", value) and not re.search(r"[.!?] [A-Z]", value):
            # A list is often meaningless without the sentence naming what it enumerates.
            yield start, start + len(value)
            continue
        # Long PDF lists can include a whole page of prose. Keep the lead-in
        # with its first item and link full sentences independently.
        # Do not split addresses or decimal numbers at their periods.
        begin = 0
        for stop in re.finditer(r'(?<=[.!?])\s+(?=[A-Z0-9])|\n(?=[-|•])', value):
            if (stop.start() - begin >= 65 and len(value) - stop.end() >= 30
                    and not value[begin:stop.start()].rstrip().endswith(":")):
                yield start + begin, start + stop.start()
                begin = stop.end()
        yield start + begin, start + len(value)


def passage_ranges(text):
    """Split passages and retain exact offsets into the source."""
    ranges = []
    for start, end in spans(text):
        value = text[start:end]
        key = " ".join(value.casefold().split())
        if not any(c.isalnum() for c in key) or key.isdigit():
            continue
        if re.match(r"^(?:fig(?:ure)?\.? \d|slide \d|the (?:following )?figure \d|question:)", key):
            continue
        if re.match(r"(?:approved by|established as per|accredited by|course outcomes?|"
                    r"\[pdf page |<a id=|learning outcomes?|lecture objectives?)", key):
            continue
        if key.endswith(":") or "\nanswer:" in value.casefold():
            continue
        # Converted slides often interleave short labels and OCR diagrams with real sentences.
        if (len(key.split()) < 6 and not re.search(r"[=|<>→:]|[.!?]$", key)
                and not re.search(r"\b(is|are|means|uses)\b", key)):
            continue
        if (value.count("\n") > 5 and len(key.split()) < 4 * value.count("\n")
                and not re.search(r"(?m)^(?:[-•*] |def |class |    \w+\s*=)", value)):
            continue
        ranges.append((start, end, key))
    return tuple(ranges)


def candidates(hits):
    choices = {}
    for number, hit in enumerate(hits, 1):
        text = hit["text"]
        sections = hit["guide"] if "guide" in hit.keys() else ()
        guide = {(a, b): title for _, title, a, b in sections}
        for start, end, key in passage_ranges(text):
            value = text[start:end]
            header = table_header(text, start, value)
            identity = (header.casefold(), key)
            # Expanding a chunk can restore a bullet, step number or the
            # start of a sentence. Keep the guide on its containing passage.
            section = guide.get((start, end)) or next(
                (title for (a, b), title in guide.items() if start <= a and b <= end), "")
            if identity in choices and not section:
                continue
            choices[identity] = Evidence(number, start, end, value, header, section)
    return sorted(choices.values(), key=lambda p: (p.source, p.start))
