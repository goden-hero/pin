"""One local database for metadata, full-text search and normalized vectors."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3

BASE = Path(__file__).resolve().parent.parent
DB_PATH = BASE / "data/study.sqlite3"

SCHEMA = """
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS documents(
    id INTEGER PRIMARY KEY,
    subject TEXT NOT NULL, path TEXT NOT NULL, stamp TEXT NOT NULL,
    title TEXT NOT NULL, unit TEXT NOT NULL, collection TEXT NOT NULL,
    original TEXT NOT NULL, document_id TEXT NOT NULL, sha256 TEXT NOT NULL,
    UNIQUE(subject,path)
);
CREATE TABLE IF NOT EXISTS chunks(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc INTEGER NOT NULL REFERENCES documents ON DELETE CASCADE,
    heading TEXT NOT NULL, location TEXT NOT NULL, images TEXT NOT NULL,
    body TEXT NOT NULL, key TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS by_doc ON chunks(doc);
CREATE INDEX IF NOT EXISTS by_key ON chunks(key);
CREATE VIRTUAL TABLE IF NOT EXISTS terms USING fts5(
    title, heading, body, tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS delete_terms AFTER DELETE ON chunks BEGIN
    DELETE FROM terms WHERE rowid = old.id;
END;
CREATE TABLE IF NOT EXISTS vectors(key TEXT PRIMARY KEY, value BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS state(id INTEGER PRIMARY KEY, revision INTEGER, model TEXT);
INSERT OR IGNORE INTO state VALUES (1,0,'');
"""


@contextmanager
def connect(path=DB_PATH):
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    try:
        with db:
            yield db
    finally:
        db.close()


def initialize(path=DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as db:
        db.executescript(SCHEMA)


def filters(subject, unit, collection):
    parts, args = [], []
    for field, value in (("subject", subject), ("unit", unit), ("collection", collection)):
        if value:
            parts.append("d." + field + "=?")
            args.append(value)
    return (" AND " + " AND ".join(parts) if parts else ""), args


def summary(db):
    rows = db.execute("""
        SELECT subject, COUNT(DISTINCT d.id) AS files, COUNT(c.id) AS chunks,
               COUNT(v.key) AS embedded
        FROM documents d LEFT JOIN chunks c ON d.id=c.doc LEFT JOIN vectors v ON c.key=v.key
        GROUP BY subject ORDER BY subject COLLATE NOCASE
    """)
    subjects = []
    for row in rows:
        info = dict(row)
        for key in ("unit", "collection"):
            values = db.execute(f"SELECT DISTINCT {key} FROM documents WHERE subject=? AND {key}!='' "
                                f"ORDER BY length({key}), {key}", (row["subject"],))
            info[key + "s"] = [value[0] for value in values]
        subjects.append(info)
    return subjects
