"""Single-address HTTP UI. Stream sources first so they remain usable without Ollama."""
from contextlib import closing
from dataclasses import asdict
import errno
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
from pathlib import Path
import re
import select
import sqlite3
from threading import Event, Lock, Thread
from urllib.parse import urlsplit
import zlib

import yaml

from . import notebook
from .ask import ask_options, previous_question
from .database import BASE, connect, summary
from .depth import answer_depth
from .embeddings import Cancelled, ModelError
from .generate import evidence_stream, no_answer, search_highlight
from .glossary import glossary
from .ingest import embed_pending, sources, sync
from .reader import read_lecture, render, scan, StaleNote
from .research import research
from .retrieve import relevant_previous, search, suggest
from .websearch import web_search

STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/pin.svg": ("pin.svg", "image/svg+xml"), "/workspace.js": ("workspace.js", "text/javascript"),
          "/workspace.css": ("workspace.css", "text/css"),
          "/study.js": ("study.js", "text/javascript"),
          "/reader.css": ("reader.css", "text/css"), "/reader.js": ("reader.js", "text/javascript"),
          "/style.css": ("style.css", "text/css"), "/book.svg": ("book.svg", "image/svg+xml")}
ERRORS = (ValueError, OSError, ModelError, sqlite3.Error, yaml.YAMLError, KeyError, TypeError)


def accepts_gzip(header):
    for item in header.lower().split(","):
        coding, _, params = item.partition(";")
        if coding.strip() == "gzip":
            if not params:
                return True
            name, _, value = params.partition("=")
            try:
                return name.strip() == "q" and 0 < float(value) <= 1
            except ValueError:
                return False
    return False


class StudyApp:
    def __init__(self, path, models):
        self.path, self.models = path, models
        self.sync_lock = Lock()
        self.worker_lock = Lock()
        self.rescan = self.pending = False
        self.generation = Lock()
        self.index_ready = Event()
        self.index_ready.set()
        self.progress = ""
        self.error = ""

    def save_note(self, payload):
        with self.sync_lock:
            note = notebook.save(self.path, sources(), payload)
        self.refresh(rescan=False)
        return note

    def refresh(self, rescan=True):
        # Saves can arrive while an embedding batch runs. Coalesce pending updates
        # and never hold the file lock during model calls.
        with self.worker_lock:
            self.rescan |= rescan
            self.pending = True
            if self.progress:
                return
            self.progress = "Reading notes" if rescan else "Updating embeddings"

        def progress(done, total):
            self.progress = f"Embedding {done} of {total}"
            if done < total:
                self.index_ready.wait()

        def worker():
            while True:
                with self.worker_lock:
                    if not self.pending:
                        self.progress = ""
                        return
                    scan_files = self.rescan
                    self.rescan = self.pending = False
                    self.error = ""
                try:
                    if scan_files:
                        self.progress = "Reading notes"
                        with self.sync_lock:
                            sync(self.path, sources())
                    embed_pending(self.path, self.models, progress, batch_size=8)
                except ERRORS as exc:
                    self.error = str(exc)

        Thread(target=worker, daemon=True).start()

    def status(self):
        with connect(self.path) as db:
            db.execute("BEGIN")
            info = summary(db)
        model, warning, choices, planner = "", "", [], ""
        try:
            tags = self.models.tags()
            planner = self.models.thinking_tag(tags)
            choices = list(self.models.available(tags))
            self.models.chat_tag(tags)
            model = choices[0]
            self.models.embedding_id(tags)
        except ModelError as exc:
            warning = str(exc)
        return dict(subjects=info, progress=self.progress, error=self.error or warning, model=model,
                    models=choices, planner=planner, explanations=True, reader_questions=True,
                    automatic_web_search=True)

    def image(self, key, index):
        with connect(self.path) as db:
            row = db.execute("""SELECT path,images FROM documents d JOIN chunks c ON c.doc=d.id
                                WHERE c.id=?""", (key,)).fetchone()
        if row:
            images = json.loads(row["images"])
            if 0 <= index < len(images) and re.fullmatch(r"(page|slide)_[0-9a-f]+\.png", images[index]):
                root = Path(row["path"]).parent.parent
                image = (root / "assets" / images[index]).resolve()
                if image.parent == root / "assets" and image.is_file():
                    return image.read_bytes()
        return None

    def events(self, data, cancelled=None):
        if not isinstance(data, dict) or not all(isinstance(v, str) for k, v in data.items() if k != "thinking"):
            raise ValueError("Expected text fields.")
        thinking = data.get("thinking", True)
        if not isinstance(thinking, bool):
            raise ValueError("Expected true or false for thinking.")
        question = data.get("question", "").strip()
        if not question or len(question) > 1200:
            raise ValueError("Ask a question between 1 and 1,200 characters.")
        scope = {key: data.get(key, "") for key in ("subject", "unit", "collection")}
        mode = data.get("mode", "ask")
        if mode not in ("ask", "search", "exact"):
            raise ValueError("Choose Ask or Search.")
        generating = mode == "ask"
        # Clients that predate multi-passage sentences understand exact spans only.
        anchor = data.get("anchor", "")
        if anchor and not generating:
            raise ValueError("Reader passages are available in Ask mode.")
        web = False
        if generating:
            question, style, web = ask_options(question, data.get("style", ""), anchor=anchor)
        previous = "" if web or anchor else relevant_previous(question, previous_question(data.get("previous", "")))
        depth = answer_depth(question, data.get("depth", "detailed"))
        model = data.get("model", "")
        models = self.models.for_request(cancelled)
        if generating:
            if not self.generation.acquire(blocking=False):
                raise ModelError("Another question is being answered. Try again shortly.")
            self.index_ready.clear()
        try:
            if web:
                if cancelled and cancelled():
                    raise Cancelled()
                if data.get("web_provider"):
                    raise ValueError("Reload pin to use automatic web search. No question was sent.")
                batches = [web_search(question, cancelled=cancelled)]
            elif generating:
                batches = research(self.path, models, question, previous=previous, thinking=thinking,
                                   depth=depth, anchor=anchor, **scope)
            else:
                batches = [search(self.path, models, question, previous=previous, exact=mode == "exact",
                                  limit=8, **scope)]
            for result in batches:
                if generating:
                    result["depth"] = depth
                    if web:
                        result["web"] = True
                    if style == "simple":
                        result["simple"] = True
                result.pop("aliases", None)
                for hit in result["hits"]:
                    if "highlight" not in hit:
                        guide = hit.get("guide")
                        hit["highlight"] = list(guide[0][2:]) if guide else search_highlight(question, hit)
                yield {"type": "sources", **result}
            if generating:
                emitted = False
                for item in evidence_stream(models, question, result["hits"], previous, model, depth, style):
                    emitted = True
                    yield {"type": "evidence", **asdict(item)}
                if not emitted:
                    yield {"type": "token", "text": no_answer(result["hits"], style, web)}
            if getattr(models, "selection_warning", ""):
                yield {"type": "warning", "text": models.selection_warning}
            yield {"type": "done"}
        finally:
            if generating:
                self.index_ready.set()
                self.generation.release()


class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        address, port = self.server.server_address
        names = {address}
        if address == "127.0.0.1":
            names.add("localhost")
        hosts = {f"{name}:{port}" for name in names}
        if port == 80:
            hosts.update(names)
        host = self.headers.get("Host")
        origins = self.headers.get_all("Origin", [])
        if (host in hosts and len(self.headers.get_all("Host", [])) == 1
                and (not origins or origins == [f"http://{host}"])):
            return True
        self.send_error(403)
        return False

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def headers_for(self, mime, size=None, *, compressed=False, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        if compressed:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def send_bytes(self, data, mime, status=200):
        compressed = (len(data) >= 1024 and mime.startswith(("text/", "application/json", "image/svg+xml"))
                      and accepts_gzip(self.headers.get("Accept-Encoding", "")))
        if compressed:
            data = gzip.compress(data, compresslevel=3)
        self.headers_for(mime, len(data), compressed=compressed, status=status)
        self.wfile.write(data)

    def notebook_request(self, action):
        status = 200
        try:
            result = action()
        except notebook.Conflict as exc:
            status, result = 409, {"error": str(exc)}
        except ValueError as exc:
            status, result = 400, {"error": str(exc)}
        except ERRORS:
            status, result = 503, {"error": "Cannot access the notebook. Check the subject folder and try again."}
        self.send_bytes(json.dumps(result).encode(), "application/json", status)

    def do_GET(self):
        if not self.allowed():
            return
        route = urlsplit(self.path).path
        if route in STATIC:
            file, mime = STATIC[route]
            self.send_bytes((BASE / "web" / file).read_bytes(), mime + "; charset=utf-8")
        elif route == "/api/status":
            self.send_bytes(json.dumps(self.server.app.status()).encode(), "application/json")
        elif route == "/api/notes":
            self.notebook_request(lambda: notebook.listing(self.server.app.path, sources()))
        elif match := re.fullmatch(r"/api/notes/(pin-[0-9a-f]{32})", route):
            self.notebook_request(lambda: notebook.read(sources(), match[1]))
        elif match := re.fullmatch(r"/read/(\d{1,15})(?:/(\d{1,10})/(\d{1,10}))?", route):
            key = int(match[1])
            try:
                lecture = read_lecture(self.server.app.path, key, int(match[2] or 0),
                                       int(match[3]) if match[3] else None)
                self.send_bytes(render(lecture, key).encode(), "text/html; charset=utf-8")
            except StaleNote:
                self.send_error(410, "Note changed or removed. Refresh the library and repeat your search.")
            except ERRORS:
                self.send_error(404, "Passage unavailable")
        elif match := re.fullmatch(r"/api/scan/(\d{1,15})/(\d{1,6})", route):
            try:
                image = scan(self.server.app.path, int(match[1]), int(match[2]))
            except ERRORS:
                image = None
            if image:
                self.send_bytes(image, "image/png")
            else:
                self.send_error(404)
        elif match := re.fullmatch(r"/api/image/(\d{1,15})/(\d{1,3})", route):
            data = self.server.app.image(int(match[1]), int(match[2]))
            if data:
                self.send_bytes(data, "image/png")
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def write_event(self, event, encoder=None):
        if event["type"] == "sources":
            # Readers resolve the ID on the server. Keep filesystem paths and asset lists local.
            fields = ("id", "title", "subject", "unit", "collection", "location", "heading", "text", "highlight")
            if event.get("web"):
                fields += ("url",)
            event = {**event, "hits": [{k: hit[k] for k in fields} for hit in event["hits"]]}
        payload = (json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        if encoder is not None:
            # Flush each event so the source cards are visible while the model runs.
            flush = zlib.Z_FINISH if event["type"] in ("done", "error") else zlib.Z_SYNC_FLUSH
            payload = encoder.compress(payload) + encoder.flush(flush)
        self.wfile.write(payload)
        self.wfile.flush()

    def do_POST(self):
        if not self.allowed():
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(415)
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= (640000 if self.path == "/api/notes" else 16000):
                raise ValueError()
            data = json.loads(self.rfile.read(length))
        except ValueError:
            self.send_error(400)
            return
        if self.path == "/api/notes":
            self.notebook_request(lambda: self.server.app.save_note(data))
        elif self.path == "/api/refresh":
            self.server.app.refresh()
            self.send_bytes(b"{}", "application/json")
        elif self.path in ("/api/suggest", "/api/glossary"):
            if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
                self.send_error(400)
                return
            scope = {key: data.get(key, "") for key in ("subject", "unit", "collection")}
            try:
                if self.path == "/api/glossary":
                    items = glossary(self.server.app.path, **scope)
                else:
                    items = suggest(self.server.app.path, data.get("question", ""), **scope)
                self.send_bytes(json.dumps(items, ensure_ascii=False).encode(), "application/json")
            except ERRORS:
                self.send_error(503)
        elif self.path == "/api/query":
            compressed = accepts_gzip(self.headers.get("Accept-Encoding", ""))
            encoder = zlib.compressobj(level=3, wbits=31) if compressed else None
            self.headers_for("application/x-ndjson; charset=utf-8", compressed=compressed)
            cancelled = None
            if hasattr(select, "POLLRDHUP") and hasattr(self.connection, "fileno"):
                poller = select.poll()
                poller.register(self.connection, select.POLLRDHUP | select.POLLERR | select.POLLHUP)
                cancelled = lambda: bool(poller.poll(0))
            try:
                with closing(self.server.app.events(data, cancelled)) as events:
                    for event in events:
                        self.write_event(event, encoder)
            except (Cancelled, BrokenPipeError, ConnectionResetError):
                return
            except ERRORS as exc:
                self.write_event({"type": "error", "text": str(exc)}, encoder)
        else:
            self.send_error(404)


def serve(path, models, port, host="127.0.0.1"):
    if not 1 <= port <= 65535:
        raise ValueError("Choose a port between 1 and 65535.")
    try:
        address = IPv4Address(host)
    except ValueError as exc:
        raise ValueError("Pass one local IPv4 address to --host. For Tailscale, run 'tailscale ip -4'.") from exc
    if address.is_unspecified or address.is_multicast or address.is_reserved:
        raise ValueError("Choose one interface's IPv4 address. pin has no login.")
    try:
        listener = ThreadingHTTPServer((str(address), port), Handler)
    except OSError as exc:
        if exc.errno == errno.EADDRNOTAVAIL:
            raise ValueError(f"{address} is not assigned to this machine. Check 'tailscale ip -4'.") from exc
        if exc.errno == errno.EADDRINUSE:
            raise ValueError(f"{address}:{port} is in use. Stop the old server or change --port.") from exc
        raise
    with listener as server:
        server.app = StudyApp(path, models)
        server.app.refresh()
        if not address.is_loopback:
            print("pin has no login. Anyone who can reach this address can read the library and edit notebook entries.")
        print(f"pin is running at http://{address}:{port} · Ctrl+C to quit", flush=True)
        server.serve_forever()
