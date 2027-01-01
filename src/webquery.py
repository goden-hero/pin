"""Write a fresh web query locally, without putting note passages in a search request."""
from collections import Counter, defaultdict
import json
import re

import httpx
import ollama

from .embeddings import Cancelled, ModelError
from .explain import CONNECTORS, stems
from .passages import candidates
from .retrieve import STOP, TOKEN, query_terms, search
from .websearch import web_search


INSTRUCTION = """Prepare a web search for a student. Return JSON with two fields.
1. "focus": spell out what the abbreviation stands for, or identify the intended meaning of an
ambiguous term. Infer it from the topic words found together in matching notes. Each list is
a different subject. If the meaning is uncertain or already clear, use an empty string.
2. "query": write a standalone search question including the original term, focus and relevant field.
Respect the student's explicit wording over the hints. Use only public concepts. Do not answer."""
SCHEMA = {"type": "object", "required": ["focus", "query"], "additionalProperties": False,
          "properties": {"focus": {"type": "string"},
                         "query": {"type": "string", "minLength": 1, "maxLength": 1200}}}
PRIVATE = re.compile(r"\S*(?:@|://|\\)\S*|(?<!\w)(?:~/|/|\.\.?/)\S+")


def topic_words(path, question, **scope):
    """Group context by matching subject without using its name or the size of the library."""
    terms = set(query_terms(question))
    if not path or not terms:
        return []
    hits = search(path, None, question, **scope, use_vectors=False, diverse=True, limit=12)["hits"]
    groups = defaultdict(Counter)
    definitions = defaultdict(set)
    for part in candidates(hits):
        words = TOKEN.findall(PRIVATE.sub(" ", part.text))
        if not terms.intersection(word.casefold() for word in words):
            continue
        # Use unordered vocabulary, including technical initialisms. Omit mixed-case names.
        context = {word for word in words if word.isalpha() and word.casefold() not in terms
                   and (word.islower() and len(word) > 2 or word.isupper() and 2 <= len(word) <= 8)}
        subject = hits[part.source - 1]["subject"]
        context -= STOP | CONNECTORS
        groups[subject].update(sorted(context))
        # A long form may occur just once, where the abbreviation is first introduced.
        if any(f"({term})" in part.text.casefold() for term in terms):
            definitions[subject].update(context)
    return [sorted(definitions[subject] | {word for word, _ in counts.most_common(12)})
            for subject, counts in groups.items() if counts]


def write_query(path, models, question, model="", **scope):
    """Only the query goes to the provider. Focus is a local check on the returned snippets."""
    payload = {"question": question, "topic_words": topic_words(path, question, **scope)}
    messages = [{"role": "system", "content": INSTRUCTION},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
    tag = models.chat_tag(models.tags(), model)
    error = "The local model couldn't prepare a web search. Nothing was sent. Try rephrasing the question."
    try:
        plan = models.chat_json(model=tag, messages=messages, format=SCHEMA, keep_alive=0,
                                options={"num_ctx": 8192, "num_predict": 256, "temperature": 0})
    except (ValueError, OSError, httpx.HTTPError, ollama.ResponseError) as exc:
        raise ModelError(error) from exc
    if not isinstance(plan, dict) or not all(isinstance(plan.get(key), str) for key in SCHEMA["required"]):
        raise ModelError(error)
    query, meaning = plan["query"].strip(), plan["focus"].strip()
    if not query:
        raise ModelError(error)
    hints = stems(" ".join(word for group in payload["topic_words"] for word in group))
    expansion = stems(meaning) - stems(question)
    # The model sometimes puts the expansion only in focus. Include it in the
    # search when matching passages also contain its terms.
    if expansion and expansion <= hints and not expansion.intersection(stems(query)):
        query += " " + meaning
    if len(query) > 1200 or not query.isprintable() or PRIVATE.search(query):
        raise ModelError(error)
    added = stems(query) - stems(question)
    focus = (expansion & added) or (hints & added)
    return query, focus


def planned_web_search(path, models, question, model="", *, cancelled=None, **scope):
    if cancelled and cancelled():
        raise Cancelled()
    query, focus = write_query(path, models, question, model, **scope)
    result = web_search(query, focus=focus, cancelled=cancelled)
    # Display the rewrite separately. Only provider snippets enter the answer prompt.
    result["search_query"] = query
    return result
