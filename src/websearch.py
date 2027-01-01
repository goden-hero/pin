"""One fresh request to the user's explicitly selected search provider."""
from time import perf_counter
from urllib.parse import urlsplit

import httpx

from .embeddings import ModelError


SEARCH_URL = "http://127.0.0.1:11434/api/experimental/web_search"
FIRECRAWL_URL = "https://api.firecrawl.dev/v2/search"
PROVIDERS = {"ollama": "Ollama", "firecrawl": "Firecrawl"}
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


def _results(response, provider):
    # Provider error bodies can contain account details or the submitted query.
    name = PROVIDERS[provider]
    status = response.status_code
    if status == 402:
        raise ModelError(f"{name} declined this search (HTTP 402 Payment Required). "
                         f"Check your {name} web search allowance or choose another provider.")
    if status == 429:
        raise ModelError(f"{name} web search has reached its rate limit (HTTP 429). Try again later.")
    if status in (401, 403):
        if provider == "firecrawl":
            raise ModelError(f"Firecrawl declined keyless access (HTTP {status}). Choose another provider.")
        raise ModelError("Web search needs Ollama cloud access. Sign in with 'ollama signin' "
                         "and check that cloud features are enabled.")
    if status == 404 and provider == "ollama":
        raise ModelError("This Ollama installation does not support web search. Update Ollama and try again.")
    if not response.is_success:
        raise ModelError(f"{name} web search is unavailable (HTTP {status}). Try again later.")

    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Invalid response")
    if provider == "ollama":
        rows = payload.get("results")
        if "results" in payload and rows is None:
            return []
    else:
        if payload.get("success") is not True or not isinstance(payload.get("data"), dict):
            raise ValueError("Invalid response")
        rows = payload["data"].get("web")
    if not isinstance(rows, list):
        raise ValueError("Missing search results")
    return rows


def web_search(question, provider="ollama"):
    """Send only the cleaned question; preserve each returned snippet verbatim."""
    if not isinstance(question, str) or not question.strip() or len(question) > 1200:
        raise ValueError("Ask a question between 1 and 1,200 characters.")
    if provider not in PROVIDERS:
        raise ValueError("Choose Ollama or Firecrawl for web search.")
    name = PROVIDERS[provider]
    if provider == "firecrawl":
        url, limit_key, snippet_key = FIRECRAWL_URL, "limit", "description"
    else:
        url, limit_key, snippet_key = SEARCH_URL, "max_results", "content"
    started = perf_counter()
    try:
        with httpx.Client(trust_env=False, follow_redirects=False,
                          timeout=httpx.Timeout(30, connect=2)) as client:
            response = client.post(url, json={"query": question, limit_key: MAX_RESULTS},
                                   headers={"Cache-Control": "no-store"})
            rows = _results(response, provider)
    except httpx.TimeoutException as exc:
        raise ModelError(f"{name} web search timed out. Try again.") from exc
    except (OSError, httpx.HTTPError) as exc:
        if provider == "firecrawl":
            raise ModelError("Cannot reach Firecrawl. Check the server's internet connection.") from exc
        raise ModelError("Cannot reach local Ollama for web search. Start it with 'ollama serve'.") from exc
    except ValueError as exc:
        raise ModelError(f"{name} returned an invalid web search response. Try again.") from exc
    hits = []
    seen = set()
    for result in rows:
        if not isinstance(result, dict):
            continue
        url, title, text = (result.get(key) for key in ("url", "title", snippet_key))
        domain = _link(url)
        if not domain or not isinstance(title, str) or not title.strip() or not isinstance(text, str) or not text.strip():
            continue
        if url in seen:
            continue
        seen.add(url)
        hits.append(dict(id="web:" + url, url=url, title=title, text=text, location=domain,
                         subject="", unit="", heading="", collection="Web"))
    return dict(mode="Web search", provider=provider, ms=round((perf_counter() - started) * 1000),
                hits=hits, warning="")
