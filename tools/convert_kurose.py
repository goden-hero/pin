#!/usr/bin/env python3
"""Convert the Kurose/Ross scan's Poppler text to page-aware Markdown."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess

TITLE = 'Computer Networking: A Top-Down Approach'
SHA256 = '41e99399f58ef00bb567b5e63ba248d07112f4cfea3d3479c0eed3f12241ce9c'
DEFAULT_OUTPUT = Path('data/books/kurose-ross/notes/computernetworks_kurose_ross.md')
CHAPTERS = {
    29: 'Computer Networks and the Internet',
    113: 'The Application Layer',
    225: 'The Transport Layer',
    343: 'The Network Layer',
    469: 'The Link Layer and Local Area Networks',
    551: 'Wireless and Mobile Networks',
    625: 'Multimedia Networking',
    715: 'Security in Computer Networks',
    799: 'Network Management',
}
# These opening pages contain only unusable title artwork or diagram OCR.
CHAPTER_TITLE_LINES = {29: 3, 113: 1, 225: 1, 343: 3, 469: 3, 551: 2, 625: 5, 715: 2, 799: 2}
SUPPRESSED = set(range(1, 9)) | set(range(19, 29)) | {112, 224, 342, 468, 798} | set(range(833, 893))
SECTION = re.compile(r'^[1-9](?:\.\d{1,2}){1,2}\.?\s+[A-Z]')

# Match only the known scan, using its contents page and printed section titles.
HEADINGS = {
    471: (r'3\.1 Link Layer:.*', '5.1 Link Layer: Introduction and Services'),
    474: (r'3\.4\.2 Where Is the Link Layer Implem.*', '5.1.2 Where Is the Link Layer Implemented?'),
    476: (r'>\.2 Lrror-Detection .*', '5.2 Error-Detection and -Correction Techniques'),
    483: (r'2\.2 Muitiple Access Protocols', '5.3 Multiple Access Protocols'),
    485: (r'5\.3\.1, Channel, Partitioning Protocols', '5.3.1 Channel Partitioning Protocols'),
    487: (r'5\.3\.2 Random Accéss Protocols', '5.3.2 Random Access Protocols'),
    495: (r'5\. 3\. \+ Local Are:.*', '5.3.4 Local Area Networks (LANs)'),
    497: (r'>\.4 Link-Layer Addressing', '5.4 Link-Layer Addressing'),
    503: (r'5\.5 -Fthernet', '5.5 Ethernet'),
    509: (r'2\.3\.2 CSMA/CD:.*', '5.5.2 CSMA/CD: Ethernet’s Multiple Access Protocol'),
    514: (r'3\.6 Link-layer Switc hes', '5.6 Link-Layer Switches'),
    521: (r'5\.6\.5, Virtual Local Area Networks .VLANS.', '5.6.5 Virtual Local Area Networks (VLANs)'),
    525: (r'5 « ri PPPrT he Point-to-Point Prot ocol', '5.7 PPP: The Point-to-Point Protocol'),
    529: (r'3\.0 Link Virtualization: A Network asa Link', '5.8 Link Virtualization: A Network as a Link Layer'),
    533: (r'3>\.9/A Day in the Life of a Web Page Request', '5.9 A Day in the Life of a Web Page Request'),
}
CORRECTIONS = {
    497: {'248 possible MAC addresses': '2⁴⁸ possible MAC addresses', 'A linklayer address': 'A link-layer address'},
    506: {'allow sie receiving adapter': 'allow the receiving adapter'},
    512: {'1OBASES': '10BASE5', '1OBASE-': '10BASE-', 'IOBASE-': '10BASE-',
          'LOOBASE-': '100BASE-', 'IOOBASE-': '100BASE-', '1000BASE- LX': '1000BASE-LX'},
    514: {'1OGBASE-T': '10GBASE-T'},
}


def source_text(source: Path | None, pdf: Path | None) -> str:
    if pdf:
        with pdf.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != SHA256:
                raise SystemExit('The converter expects the original Kurose/Ross fifth edition scan.')
        exe = shutil.which('pdftotext')
        if not exe:
            raise SystemExit('pdftotext is required with --pdf; alternatively pass --source with Poppler -layout text.')
        return subprocess.run([exe, '-layout', str(pdf), '-'], check=True, stdout=subprocess.PIPE).stdout.decode('utf-8', 'replace')
    if source is None:
        raise SystemExit('provide --source or --pdf')
    return source.read_text(encoding='utf-8', errors='replace')


def is_running_header(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    # Ordinary body lines (including labels such as "Preamble (8 bytes)")
    # can contain a protocol name and digits. Running heads are set in caps.
    if not letters or sum(c.isupper() for c in letters) / len(letters) < 0.78:
        return False
    u = re.sub(r"[^A-Z0-9 ]", " ", s.upper())
    u = re.sub(r"\s+", " ", u).strip()
    has_topic = bool(re.search(r"\b(?:ETHERNET|INTERNET|APPLICATION|TRANSPORT|NETWORK|LINK|WIRELESS|MULTIMEDIA|SECURITY|MANAGEMENT)\b", u))
    has_folio = bool(re.search(r"\b\d{1,3}\b", u))
    known_head = u in {
        "THE LINK LAYER AND LOCAL AREA NETWORKS", "APPLICATION LAYER",
        "NETWORK LAYER", "WIRELESS AND MOBILE NETWORKS", "ETHERNET",
    }
    return has_topic and (has_folio or known_head)


def clean_page(raw: str, page_no: int) -> str:
    if page_no in SUPPRESSED:
        return ''
    lines = raw.replace('\x0c', '').splitlines()
    if page_no in CHAPTER_TITLE_LINES:
        nonempty = 0
        filtered = []
        for line in lines:
            if line.strip():
                nonempty += 1
                if nonempty <= CHAPTER_TITLE_LINES[page_no]:
                    continue
            filtered.append(line)
        lines = filtered
    # Remove a running head only near the top; body headings remain untouched.
    nonempty_ix = [i for i, line in enumerate(lines) if line.strip()]
    for i in nonempty_ix[:3]:
        # Some odd pages have the page number after the running chapter title.
        line = lines[i].strip()
        if is_running_header(line) or (i == nonempty_ix[0] and re.search(r'[A-Z]{3}.* \d{2,3}$', line)
                                       and not re.search(r'[a-z]', line)):
            lines[i] = ''

    entries = []
    for line in lines:
        s = line.strip()
        indent = len(line) - len(line.lstrip())
        if page_no in HEADINGS:
            match, heading = HEADINGS[page_no]
            if re.fullmatch(match, ' '.join(s.split()), re.I):
                s = heading
        if not s or re.fullmatch(r'\d{1,4}', s):
            entries.append((indent, '', True)); continue
        # Discard short, low-information diagram fragments and isolated OCR labels.
        words = re.findall(r"[A-Za-z]{2,}(?:['’-][A-Za-z]+)?", s)
        alpha = sum(c.isalpha() for c in s)
        ending = (entries and len(entries[-1][1]) >= 35 and not entries[-1][1].endswith(('.', '!', '?'))
                  and re.search(r'[a-z0-9][.?!][”"]?$', s) and not re.search(r'\s{3,}', s))
        if not ending and not SECTION.match(s) and (len(s) < 5 or (len(words) <= 2 and alpha < 12 and not re.search(r'[=<>+*/{}();]', s))):
            continue
        entries.append((indent, s, False))

    blocks: list[str] = []
    current: list[str] = []
    previous_indent: int | None = None
    def flush() -> None:
        nonlocal current
        if current:
            blocks.append(' '.join(current))
            current = []

    for indent, s, blank in entries:
        if blank:
            flush(); previous_indent = None
            continue
        # Poppler indents paragraph first lines farther than their wrapped lines.
        # Ordered and bullet lists must retain item boundaries before headings.
        if re.match(r'^(?:\d+[.)]|[-*•])\s+', s):
            flush(); blocks.append(s); previous_indent = indent; continue
        if SECTION.match(s):
            flush(); blocks.append(s); previous_indent = indent; continue
        if current and previous_indent is not None and indent > previous_indent + 1:
            flush()
        if current and current[-1].endswith('-') and s[:1].islower():
            current[-1] = current[-1][:-1] + s
        elif not current and blocks and re.match(r'^\d+[.)]\s+', blocks[-1]):
            if blocks[-1].endswith('-') and s[:1].islower():
                blocks[-1] = blocks[-1][:-1] + s
            else:
                blocks[-1] += ' ' + s
        else:
            current.append(s)
        previous_indent = indent
    flush()

    # Captions can be concatenated to the final OCR label line of a diagram.
    # Keep the last caption occurrence and any complete prose before diagram debris.
    for pos, block in enumerate(blocks):
        matches = list(re.finditer(r'\bFigure\s+\d+[.,]\d+\s*[¢©|%]', block, re.I))
        if matches:
            caption = matches[-1]
            prefix = block[:caption.start()]
            stops = [m.end() for m in re.finditer(r'[.!?][”’\"]?', prefix)]
            if stops:
                prefix = prefix[:stops[-1]]
            else:
                prefix = ''
            blocks[pos] = (prefix.strip() + ' ' + block[caption.start():].strip()).strip()

    # Diagram OCR commonly sits immediately before a Figure caption. Drop only a
    # short preceding block with no sentence prose, preserving full nearby text.
    i = 1
    while i < len(blocks):
        if re.match(r'^Figure\s+\d+[.,]\d+\s*[¢©|%]', blocks[i], re.I):
            while i > 0:
                prev = blocks[i - 1]
                if len(prev) >= 260 or re.search(r'[.!?][”’\"]?$', prev):
                    break
                del blocks[i - 1]
                i -= 1
        i += 1

    out = []
    if page_no in CHAPTERS:
        out.append('# ' + CHAPTERS[page_no])
    for b in blocks:
        b = re.sub(r'\s+', ' ', b).strip()
        if not b:
            continue
        for before, after in CORRECTIONS.get(page_no, {}).items():
            b = b.replace(before, after)
        if len(b) <= 100 and SECTION.match(b):
            out.append('## ' + b)
        elif re.fullmatch(r'[A-Z][A-Z0-9 ,:;()’“”\-—/]{7,}', b):
            out.append('### ' + b)
        else:
            out.append(b)
    return '\n\n'.join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--source', type=Path, help='Poppler pdftotext -layout output')
    group.add_argument('--pdf', type=Path, help='PDF to convert (runs pdftotext -layout)')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--render', action='store_true', help='Also render original page images with Ghostscript')
    args = parser.parse_args()
    if args.render and not args.pdf:
        parser.error('--render requires --pdf')
    pages = source_text(args.source, args.pdf).removesuffix('\f').split('\f')
    if len(pages) != 892:
        raise SystemExit(f'Expected 892 pages; found {len(pages)}')
    out = [f'---\ntitle: "{TITLE}"\nedition: 5\ncollection: Notes\noriginal_path: computernetworks_kurose_ross.pdf\npage_count: 892\nsha256: {SHA256}\n---']
    for n, raw in enumerate(pages, 1):
        out.extend(['', f'<!-- page: {n} -->', f'![Original page {n}](../assets/page_{n:04d}.png)'])
        text = clean_page(raw, n)
        if text:
            out.extend(['', text])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.render:
        assets = args.output.parent.parent / 'assets'
        assets.mkdir(parents=True, exist_ok=True)
        subprocess.run(['gs', '-q', '-dSAFER', '-dNOPAUSE', '-dBATCH', '-sDEVICE=pnggray', '-r216',
                        f'-sOutputFile={assets}/page_%04d.png', '-c', '{ 1.85 mul 1 min } settransfer',
                        '-f', str(args.pdf.resolve())], check=True)
    args.output.write_text('\n'.join(out) + '\n', encoding='utf-8')
    print(f'Wrote {args.output} ({args.output.stat().st_size:,} bytes, {len(pages)} pages)')

if __name__ == '__main__':
    main()
