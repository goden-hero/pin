"""Markdown written by pin lives separately from the converted lecture files."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from uuid import uuid4

from .chunker import chunks
from .database import connect
from .ingest import FORMAT, _insert
from .loader import Note, parse

COLLECTION = "My notes"
KEY = re.compile(r"pin-[0-9a-f]{32}")


class Conflict(ValueError):
    """Another browser or an external editor changed this file."""


def folder(subject):
    root = subject.root
    if not root.is_dir():
        raise ValueError("The selected subject folder is unavailable.")
    base = root if (root / "metadata/manifest.json").is_file() else root / "KnowledgeBase"
    directory = base / "notes" / "pin"
    if directory.resolve() != directory:
        raise ValueError("The notebook folder must not contain symbolic links.")
    return directory


def listing(db_path, subjects):
    folders = {s.name: folder(s) for s in subjects}
    notes = []
    with connect(db_path) as db:
        rows = db.execute("""SELECT document_id,subject,title,unit,path,stamp FROM documents
                             WHERE collection=? ORDER BY id DESC""", (COLLECTION,))
        for row in rows:
            key = row["document_id"]
            root = folders.get(row["subject"])
            if not root or not KEY.fullmatch(key) or Path(row["path"]) != root / (key + ".md"):
                continue
            notes.append(dict(id=key, title=row["title"], unit=row["unit"], subject=row["subject"],
                              updated=int(row["stamp"].split(":")[1]) // 1_000_000))
    notes.sort(key=lambda note: -note["updated"])
    return dict(subjects=list(folders), notes=notes)


def read(subjects, key):
    if not KEY.fullmatch(key):
        raise ValueError("Invalid note ID.")
    for subject in subjects:
        path = folder(subject) / (key + ".md")
        if path.is_file() and not path.is_symlink():
            data = path.read_bytes()
            note = parse(path, {}, data)
            if note.collection == COLLECTION and note.document_id == key:
                return dict(id=key, subject=subject.name, unit=note.unit, title=note.title, body=note.body,
                            version=sha256(data).hexdigest())
    raise Conflict("This note is unavailable. Reopen the notebook or save a new copy.")


def _write(path, data):
    # A temporary file in the same directory makes replacement atomic on disk.
    with NamedTemporaryFile(dir=path.parent, prefix=".pin-", delete=False) as temp:
        try:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
            temp.close()
            os.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def save(db_path, subjects, payload):
    if not isinstance(payload, dict) or not all(isinstance(v, str) for v in payload.values()):
        raise ValueError("Expected text fields.")
    subject = next((s for s in subjects if s.name == payload.get("subject")), None)
    if not subject:
        raise ValueError("Choose an existing subject.")
    title = payload.get("title", "").strip()
    body = payload.get("body", "").replace("\r\n", "\n").replace("\r", "\n")
    unit = payload.get("unit", "").strip()
    if not 1 <= len(title) <= 200 or not body.strip() or len(body) > 50000 or len(unit) > 40:
        raise ValueError("Enter a title and up to 50,000 characters of notes.")
    if any(ord(c) < 32 for c in title + unit) or "\0" in body:
        raise ValueError("The note contains unsupported control characters.")
    directory = folder(subject)
    key = payload.get("id", "")
    if key:
        if not KEY.fullmatch(key):
            raise ValueError("Invalid note ID.")
    else:
        key = "pin-" + uuid4().hex
    path = directory / (key + ".md")
    metadata = dict(title=title, unit=unit, subject=subject.name, collection=COLLECTION, document_id=key)
    # JSON in the YAML header keeps student input out of the field names and delimiters.
    data = ("---\n" + json.dumps(metadata, ensure_ascii=False) + "\n---\n" + body).encode()
    note = Note(path, title, unit, COLLECTION, path.name, key, "", body)
    if not any(chunks(note)):
        raise ValueError("Add some searchable text to the note.")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.resolve() != directory or path.is_symlink():
        raise ValueError("Cannot save to a symbolic link.")
    with connect(db_path) as db:
        db.execute("BEGIN IMMEDIATE")
        old = None
        if payload.get("id"):
            current = read([subject], key)
            old = path.read_bytes()
            if current["version"] != payload.get("version") or sha256(old).hexdigest() != current["version"]:
                raise Conflict("This note changed elsewhere. Reopen it or save your draft as a copy.")
            if old == data:
                return current
        elif path.exists():
            raise Conflict("Could not create the note. Try again.")
        _write(path, data)
        try:
            stat = path.stat()
            stamp = f"{FORMAT}:{stat.st_mtime_ns}:{stat.st_size}"
            db.execute("DELETE FROM documents WHERE subject=? AND path=?", (subject.name, str(path)))
            _insert(db, subject, path, stamp, {})
            db.execute("DELETE FROM vectors WHERE NOT EXISTS (SELECT 1 FROM chunks WHERE key=vectors.key)")
            db.execute("UPDATE state SET revision=revision+1")
            db.commit()
        except Exception:
            if old is None:
                path.unlink(missing_ok=True)
            else:
                _write(path, old)
            raise
    return dict(id=key, subject=subject.name, unit=unit, title=title, body=body, version=sha256(data).hexdigest())
