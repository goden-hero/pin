"""Fresh, keyless searches for explicitly tagged questions only."""
from html.parser import HTMLParser
from time import perf_counter
from urllib.parse import parse_qs, urlsplit

import httpx

from .embeddings import Cancelled, ModelError
from .explain import stems


DUCKDUCKGO_URL = "https://html.duckduckgo.com/html/"
FIRECRAWL_URL = "https://api.firecrawl.dev/v2/search"
PROVIDERS = {"duckduckgo": "DuckDuckGo", "firecrawl": "Firecrawl"}
MAX_RESULTS = 5


def _link(value):
    if not isinstance(value, str) or any(c.isspace() or ord(c) < 32 for c in value):
        return None
    try:
        parts = urlsplit(value)
        if (parts.scheme not in ("http", "https") or not parts.hostname
                or parts.username is not None or parts.password is not None
                or "\\" in value):
            return None
        parts.port  # Reject malformed ports, including values outside the valid range.
        return parts.hostname
    except ValueError:
        return None


def _destination(href):
    """Unwrap DuckDuckGo result links locally. Never visit the destination."""
    try:
        link = urlsplit(href)
        if link.hostname in ("duckduckgo.com", "html.duckduckgo.com") or href.startswith("/l/"):
            if link.path.rstrip("/") == "/l":
                return parse_qs(link.query).get("uddg", [""])[0]
            if link.path == "/y.js":  # Sponsored redirect.
                return ""
        return href
    except ValueError:
        return ""


class _DuckResults(HTMLParser):
    """Read visible text from each organic result, keeping its title and snippet together."""
    def __init__(self):
        super().__init__()
        self.rows = []
        self.depth = 0
        self.field = ""
        self.challenge = self.empty = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if tag == "form" and attrs.get("id") in ("challenge-form", "img-form"):
            self.challenge = True
        if "no-results" in classes or "no-results__message" in classes:
            self.empty = True
        if tag == "div":
            if self.depth:
                self.depth += 1
            elif "web-result" in classes and "result--ad" not in classes:
                self.depth = 1
                self.row = {"title": "", "description": "", "url": ""}
        if self.depth and tag == "a":
            self.field = ""
            if "result__a" in classes:
                self.row["url"] = _destination(attrs.get("href") or "")
                self.field = "title"
            elif "result__snippet" in classes:
                self.field = "description"
        if self.field and tag == "br":
            self.handle_data(" ")

    def handle_data(self, data):
        if self.field:
            self.row[self.field] += data

    def handle_endtag(self, tag):
        if tag == "a":
            self.field = ""
        if self.depth and tag == "div":
            self.depth -= 1
            if not self.depth:
                self.rows.append(self.row)
                self.field = ""


def _duckduckgo(client, question):
    response = client.post(DUCKDUCKGO_URL, data={"q": question}, headers={"Accept": "text/html"})
    if response.status_code == 202:
        raise ModelError("DuckDuckGo requested a browser check.")
    response.raise_for_status()
    page = _DuckResults()
    page.feed(response.text)
    page.close()
    if page.challenge:
        raise ModelError("DuckDuckGo requested a browser check.")
    if not page.rows and not page.empty:
        raise ModelError("DuckDuckGo returned an unrecognized page.")
    return page.rows


def _firecrawl(client, question):
    response = client.post(FIRECRAWL_URL, json={"query": question, "limit": MAX_RESULTS})
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or payload.get("success") is not True or not isinstance(payload.get("data"), dict):
        raise ValueError("Invalid response")
    rows = payload["data"].get("web")
    if not isinstance(rows, list):
        raise ValueError("Missing search results")
    return rows


def _hits(rows):
    hits = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        url, title, text = (row.get(key) for key in ("url", "title", "description"))
        domain = _link(url)
        if not domain or not isinstance(title, str) or not title.strip() or not isinstance(text, str) or not text.strip():
            continue
        if url in seen:
            continue
        seen.add(url)
        hits.append(dict(id="web:" + url, url=url, title=title, text=text, location=domain,
                         subject="", unit="", heading="", collection="Web"))
    return hits


def web_search(question, *, focus=(), cancelled=None):
    """Try a second search only if the first failed or had no usable snippets."""
    if not isinstance(question, str) or not question.strip() or len(question) > 1200:
        raise ValueError("Ask a question between 1 and 1,200 characters.")
    started = perf_counter()
    failures = []
    for provider, search in (("duckduckgo", _duckduckgo), ("firecrawl", _firecrawl)):
        if cancelled and cancelled():
            raise Cancelled()
        name = PROVIDERS[provider]
        try:
            # Isolate cookies and connections, including between fallback attempts.
            with httpx.Client(trust_env=False, follow_redirects=False, timeout=httpx.Timeout(30, connect=8),
                              headers={"Cache-Control": "no-store"}) as client:
                hits = _hits(search(client, question))
                if focus:
                    # A shared acronym alone cannot distinguish different meanings.
                    hits = [hit for hit in hits if stems(hit["title"] + " " + hit["text"]).intersection(focus)]
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            detail = "reached its rate limit" if status == 429 else "was unavailable"
            failures.append(f"{name} {detail} (HTTP {status}).")
        except httpx.TimeoutException:
            failures.append(f"{name} timed out.")
        except (OSError, httpx.HTTPError):
            failures.append(f"Could not reach {name}.")
        except ModelError as exc:
            failures.append(str(exc))
        except (ValueError, AssertionError):
            failures.append(f"{name} returned an invalid search response.")
        else:
            if hits or provider == "firecrawl":
                return dict(mode="Web search", provider=provider, ms=round((perf_counter() - started) * 1000),
                            hits=hits, warning="")
            failures.append(f"{name} returned no usable snippets.")
    raise ModelError(" ".join(failures))
