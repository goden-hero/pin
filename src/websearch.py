"""Explicit web searches through the user's signed-in local Ollama service."""
from time import perf_counter
from urllib.parse import urlsplit

import httpx

from .embeddings import ModelError


SEARCH_URL = "http://127.0.0.1:11434/api/experimental/web_search"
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


def web_search(question):
    """Send only the cleaned question; preserve each returned snippet verbatim."""
    if not isinstance(question, str) or not question.strip() or len(question) > 1200:
        raise ValueError("Ask a question between 1 and 1,200 characters.")
    started = perf_counter()
    try:
        with httpx.Client(trust_env=False, follow_redirects=False,
                          timeout=httpx.Timeout(30, connect=2)) as client:
            response = client.post(SEARCH_URL, json={"query": question, "max_results": MAX_RESULTS},
                                   headers={"Cache-Control": "no-store"})
            if response.status_code in (401, 403):
                raise ModelError("Web search needs Ollama cloud access. Sign in with 'ollama signin' "
                                 "and check that cloud features are enabled.")
            if response.status_code == 429:
                raise ModelError("Web search has reached its rate limit. Try again later.")
            if response.status_code == 404:
                raise ModelError("This Ollama installation does not support web search. Update Ollama and try again.")
            if not response.is_success:
                raise ModelError("Ollama web search is unavailable. Try again later.")
            payload = response.json()
    except httpx.TimeoutException as exc:
        raise ModelError("Web search timed out. Try again.") from exc
    except (OSError, httpx.HTTPError) as exc:
        raise ModelError("Cannot reach local Ollama for web search. Start it with 'ollama serve'.") from exc
    except ValueError as exc:
        raise ModelError("Ollama returned an invalid web search response. Try again.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("results", False), (list, type(None))):
        raise ModelError("Ollama returned an invalid web search response. Try again.")
    hits = []
    seen = set()
    for result in payload["results"] or ():
        if not isinstance(result, dict):
            continue
        url, title, text = (result.get(key) for key in ("url", "title", "content"))
        domain = _link(url)
        if not domain or not isinstance(title, str) or not title.strip() or not isinstance(text, str) or not text.strip():
            continue
        if url in seen:
            continue
        seen.add(url)
        hits.append(dict(id="web:" + url, url=url, title=title, text=text, location=domain,
                         subject="", unit="", heading="", collection="Web"))
    return dict(mode="Web search", ms=round((perf_counter() - started) * 1000), hits=hits, warning="")
