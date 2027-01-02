"""Local Ollama access for indexing and answering questions."""
from contextlib import closing
from copy import copy
import json
import re

import httpx
import numpy as np
import ollama

from .context import ContextOverflow

EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.1:8b"
CHAT_MODELS = (CHAT_MODEL, "mistral:7b")
INSTRUCT = "qwen3:4b-instruct"
THINKING_MODEL = "qwen3:4b"


class ModelError(RuntimeError):
    pass


class Cancelled(Exception):
    """The caller left while a model was running."""


def normalized(vectors, expected):
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2 or len(arr) != expected or arr.shape[1] == 0:
        raise ModelError("Incomplete embedding batch from Ollama.")
    lengths = np.linalg.norm(arr, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ModelError("Invalid embedding from Ollama.")
    return arr / lengths


class Models:
    def __init__(self, client=None):
        self.client = client or ollama.Client(host="http://127.0.0.1:11434", trust_env=False,
                                               timeout=httpx.Timeout(300, connect=2),
                                               follow_redirects=False)
        self.cancelled = None
        self.selection_warning = ""

    def for_request(self, cancelled=None):
        """Isolate cancellation and warnings while sharing the HTTP connection pool."""
        request = copy(self)
        request.cancelled = cancelled
        request.selection_warning = ""
        return request

    def chat_json(self, **kwargs):
        """Close Ollama's streamed request when the browser stops reading."""
        if self.cancelled and self.cancelled():
            raise Cancelled()
        parts = []
        whitespace = 0
        with closing(self.client.chat(stream=True, **kwargs)) as stream:
            for event in stream:
                if self.cancelled and self.cancelled():
                    raise Cancelled()
                options = kwargs.get("options", {})
                if (getattr(event, "prompt_eval_count", None) and options.get("num_ctx")
                        and event.prompt_eval_count + options.get("num_predict", 0) > options["num_ctx"]):
                    raise ContextOverflow("The source needs a smaller model input window.")
                if event.message.content:
                    piece = event.message.content
                    whitespace = (whitespace + len(piece) if piece.isspace()
                                  else len(piece) - len(piece.rstrip()))
                    if whitespace > 128:
                        raise ValueError("The model stopped producing JSON content.")
                    parts.append(piece)
        return json.loads("".join(parts))

    def tags(self):
        try:
            return {m.model or m.name: m for m in self.client.list().models}
        except (OSError, httpx.HTTPError, ollama.ResponseError) as exc:
            raise ModelError("Cannot reach local Ollama. Start it with 'ollama serve'.") from exc

    @staticmethod
    def available(tags, names=CHAT_MODELS):
        choices = {}
        for name in names:
            family, size = name.split(":")
            alias = family + ":latest"
            latest = tags.get(alias)
            if name in tags:
                choices[name] = name
            elif latest and latest.details and re.fullmatch(size[:-1] + r"(?:\.\d+)?B",
                                                            latest.details.parameter_size or "", re.I):
                choices[name] = alias
        return choices

    @classmethod
    def thinking_tag(cls, tags):
        return INSTRUCT if INSTRUCT in tags else cls.available(tags, (THINKING_MODEL,)).get(THINKING_MODEL, "")

    @classmethod
    def chat_tag(cls, tags, requested=""):
        if requested and requested not in CHAT_MODELS:
            raise ModelError("Unsupported chat model.")
        choices = cls.available(tags)
        name = requested or next(iter(choices), CHAT_MODEL)
        if name not in choices:
            raise ModelError(f"Install the model with 'ollama pull {name}'.")
        return choices[name]

    @staticmethod
    def embedding_id(tags):
        model = tags.get(EMBEDDING_MODEL + ":latest") or tags.get(EMBEDDING_MODEL)
        if not model:
            raise ModelError(f"Install embeddings with 'ollama pull {EMBEDDING_MODEL}'.")
        return EMBEDDING_MODEL + "@" + (model.digest or "latest").removeprefix("sha256:")

    def embed(self, texts):
        try:
            response = self.client.embed(model=EMBEDDING_MODEL, input=texts, truncate=False, keep_alive=0)
        except (OSError, httpx.HTTPError, ollama.ResponseError) as exc:
            raise ModelError(f"Embedding failed. {exc}") from exc
        return normalized(response.embeddings, len(texts))

    def query(self, question):
        return self.embed(["search_query: " + question])[0]
