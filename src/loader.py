"""Discover local notes, respecting the converted KnowledgeBase layout."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

import yaml

EXTENSIONS = {".md", ".markdown", ".txt", ".rst"}
FRONT = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|$)", re.S)


@dataclass(frozen=True)
class Note:
    path: Path
    title: str
    unit: str
    collection: str
    original: str
    document_id: str
    sha256: str
    body: str


def discover(root: Path, simulator=False):
    """Yield (file, manifest metadata). Never follow links outside the subject."""
    if not root.is_dir():
        raise ValueError(f"Notes folder does not exist: {root}")
    for folder, dirs, files in root.walk(on_error=_raise):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
        manifest = folder / "metadata/manifest.json"
        if manifest.is_file() and manifest.resolve().is_relative_to(root):
            dirs.clear()
            personal = folder / "notes" / "pin"
            # pin owns this subfolder. The converter owns the manifest and all other outputs.
            if personal.is_dir() and personal.resolve() == personal:
                for path in sorted(personal.glob("pin-*.md")):
                    if path.is_file() and not path.is_symlink() and re.fullmatch(r"pin-[0-9a-f]{32}", path.stem):
                        yield path, {}
            for entry in json.loads(manifest.read_text(encoding="utf-8"))["documents"]:
                group = entry.get("collection") or ""
                if group.startswith("ns-3") and (not simulator or group.endswith("Simulation data")):
                    continue
                path = (folder / entry["output"]).resolve()
                if (path.is_relative_to(folder / "notes") and path.suffix.lower() in EXTENSIONS
                        and path.is_file()):
                    yield path, entry
            continue
        for name in sorted(files):
            path = folder / name
            if not name.startswith(".") and path.suffix.lower() in EXTENSIONS and not path.is_symlink():
                yield path, {}


def _raise(exc):
    raise exc


def load(path: Path, fallback: dict) -> Note:
    return parse(path, fallback, path.read_bytes())


def parse(path: Path, fallback: dict, data: bytes) -> Note:
    body = data.decode("utf-8-sig").replace("\r\n", "\n")
    meta = fallback
    if front := FRONT.match(body):
        values = yaml.safe_load(front[1])
        if isinstance(values, dict):
            meta = fallback | values
            body = body[front.end():]
    return Note(path, str(meta.get("title") or path.stem)[:200], str(meta.get("unit") or ""),
                str(meta.get("collection") or "Notes"), str(meta.get("original_path") or path.name),
                str(meta.get("document_id") or ""), str(meta.get("sha256") or sha256(data).hexdigest()), body)
