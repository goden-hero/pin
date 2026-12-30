"""Incremental text indexing followed by resumable batches of dense embeddings."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from .chunker import Passage, chunks
from .database import BASE, connect
from .embeddings import ModelError
from .loader import discover, load

FORMAT = 1


@dataclass(frozen=True)
class Subject:
    name: str
    root: Path
    simulator: bool = False
    replacements: tuple[tuple[Path, Path], ...] = ()


def sources(base=BASE):
    config = json.loads((base / "subjects.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("subjects.json must map subject names to note folders.")
    folders = base / "data/notes"
    if folders.is_dir():
        for path in sorted(folders.iterdir()):
            if path.is_dir() and not path.is_symlink() and not path.name.startswith("."):
                config.setdefault(path.name, str(path))
    result = []
    for name, spec in config.items():
        if isinstance(spec, str):
            spec = {"path": spec}
        if not (name.strip() and isinstance(spec, dict) and isinstance(spec.get("path"), str)
                and spec["path"].strip() and isinstance(spec.get("include_simulator", False), bool)):
            raise ValueError(f"Invalid subject entry in subjects.json for {name!r}.")
        root = (base / Path(spec["path"]).expanduser()).resolve()
        replacements = []
        books = spec.get("replacements", {})
        if not isinstance(books, dict):
            raise ValueError(f"Invalid book replacements for {name}.")
        for old, new in books.items():
            if not isinstance(new, str) or not new.strip() or not old.strip():
                raise ValueError(f"Invalid book replacement for {name}.")
            source, corrected = (root / old).resolve(), (base / new).resolve()
            if not source.is_relative_to(root) or not corrected.is_relative_to((base / "data/books").resolve()):
                raise ValueError(f"Invalid book replacement for {name}.")
            replacements.append((source, corrected))
        result.append(Subject(name, root, spec.get("include_simulator", False), tuple(replacements)))
    return result


def _insert(db, subject, path, stamp, meta):
    note = load(path, meta)
    doc = db.execute("""
        INSERT INTO documents(subject,path,stamp,title,unit,collection,original,document_id,sha256)
        VALUES (?,?,?,?,?,?,?,?,?)
    """, (subject.name, str(path), stamp, note.title, note.unit, note.collection, note.original,
          note.document_id, note.sha256)).lastrowid
    for part in chunks(note):
        digest = sha256(part.for_embedding(note.title).encode()).hexdigest()
        row = db.execute("""
            INSERT INTO chunks(doc,heading,location,images,body,key) VALUES (?,?,?,?,?,?)
        """, (doc, part.heading, part.location, json.dumps(part.images), part.text, digest)).lastrowid
        db.execute("INSERT INTO terms(rowid,title,heading,body) VALUES (?,?,?,?)",
                   (row, note.title, part.heading, part.text))


def sync(path, subjects):
    """Publish the complete text snapshot atomically. Keep vectors for unchanged passages."""
    files = {}
    for subject in subjects:
        entries = dict(discover(subject.root, subject.simulator))
        for original, replacement in subject.replacements:
            if not replacement.is_file():
                raise ValueError(f"Missing corrected edition: {replacement.name}")
            entries.pop(original, None)
            entries[replacement] = {}
        for file, meta in entries.items():
            # Prefer the current editable file to its archived Markdown conversion.
            if meta.get("original_path") and subject.root / meta["original_path"] in entries:
                continue
            stat = file.stat()
            stamp = f"{FORMAT}:{stat.st_mtime_ns}:{stat.st_size}"
            files[subject.name, str(file)] = (subject, file, stamp, meta)

    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        previous = {(r["subject"], r["path"]): r["stamp"] for r in
                    db.execute("SELECT subject,path,stamp FROM documents")}
        removed = previous.keys() - files.keys()
        changed = [key for key, spec in files.items() if previous.get(key) != spec[2]]
        if changed or removed:
            db.executemany("DELETE FROM documents WHERE subject=? AND path=?", [*removed, *changed])
            for key in changed:
                _insert(db, *files[key])
            db.execute("DELETE FROM vectors WHERE NOT EXISTS (SELECT 1 FROM chunks WHERE key=vectors.key)")
            db.execute("UPDATE state SET revision=revision+1")
        return len(changed), len(removed)


def embed_pending(path, models, progress=lambda done, total: None, batch_size=12):
    """Commit each successful batch. No transactions are held during inference."""
    with connect(path) as db:
        identity = models.embedding_id(models.tags())
        with db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT model FROM state").fetchone()[0] != identity:
                db.execute("DELETE FROM vectors")
                db.execute("UPDATE state SET model=?, revision=revision+1", (identity,))
        pending = db.execute("""
            SELECT MIN(c.id) FROM chunks c LEFT JOIN vectors v ON c.key=v.key
            WHERE v.key IS NULL GROUP BY c.key ORDER BY MIN(c.id)
        """).fetchall()
        total = len(pending)
        progress(0, total)
        for offset in range(0, total, batch_size):
            ids = [r[0] for r in pending[offset:offset + batch_size]]
            placeholders = ",".join("?" for _ in ids)
            rows = db.execute(f"""
                SELECT c.key,d.title,c.heading,c.body FROM chunks c JOIN documents d ON c.doc=d.id
                WHERE c.id IN ({placeholders}) AND NOT EXISTS (SELECT 1 FROM vectors v WHERE v.key=c.key)
                ORDER BY c.id
            """, ids).fetchall()
            if not rows:
                progress(min(offset + batch_size, total), total)
                continue
            texts = [Passage(r["heading"], "", r["body"], ()).for_embedding(r["title"]) for r in rows]
            vectors = models.embed(texts)
            with db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT model FROM state").fetchone()[0] != identity:
                    raise ModelError("Embedding model changed mid-index. Run index again.")
                db.executemany("""
                    INSERT OR IGNORE INTO vectors SELECT ?,? WHERE EXISTS (SELECT 1 FROM chunks WHERE key=?)
                """, [(r["key"], v.tobytes(), r["key"]) for r, v in zip(rows, vectors, strict=True)])
                db.execute("UPDATE state SET revision=revision+1")
            progress(min(offset + batch_size, total), total)
    return total
