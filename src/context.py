"""Budget actual chat prompts and split evidence without changing source offsets."""
from dataclasses import replace
import json
import re


_WORDS = re.compile(r"[A-Za-z]+|[0-9]+|\s+|[^A-Za-z0-9\s]+")
_BREAKS = re.compile(r"\n\s*\n|(?<=[.!?])\s+|\n|\s+")


def estimate(messages):
    """Conservative tokenizer-free estimate for Llama, Mistral and Qwen chat.

    Count actual message values, including the caller's rendered JSON content,
    so escaping and metadata contribute without encoding JSON a second time.
    Ordinary English gets about three characters per token; long
    runs and numbers get two, punctuation and non-ASCII get UTF-8 byte costs.
    This is an estimate, not an exact tokenizer or a guarantee for every model.
    The reserve covers chat delimiters and the assistant generation prefix.
    """
    rendered = "\n".join(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                         for message in messages for value in message.values())
    tokens = 64 + 16 * len(messages)
    for match in _WORDS.finditer(rendered):
        value = match[0]
        if value.isascii() and value.isalpha():
            divisor = 2 if len(value) > 20 else 3
            tokens += (len(value) + divisor - 1) // divisor
        elif value.isascii() and value.isdigit():
            tokens += (len(value) + 1) // 2
        elif value.isspace():
            # A single space preceding a word normally belongs to its token.
            tokens += 0 if value == " " else (len(value) + 1) // 2
        else:
            tokens += len(value.encode("utf-8"))
    return tokens


def batches(parts, build, num_ctx, num_predict):
    """Yield evidence lists whose fully built messages fit the input budget.

    Oversize text is split at paragraph, sentence, line or word boundaries,
    falling back to Unicode code points. Every character and source offset is
    retained. A table header too large even for a one-character row loses its
    redundant metadata copy; callers must also supply source headers as text.
    Other fixed metadata that cannot fit raises ValueError rather than silently
    removing context. An empty input yields one empty batch.
    """
    budget = num_ctx - num_predict
    if budget <= 0 or estimate(build([])) > budget:
        raise ValueError("Fixed prompt exceeds the model context budget.")

    def fits(items):
        return estimate(build(items)) <= budget

    group = []
    emitted = False
    for original in parts:
        part = original
        offset = 0
        while offset < len(part.text) or not part.text:
            remaining = len(part.text) - offset
            # A bounded probe prevents repeated rendering of a long remaining
            # tail. Further fragments can share the same batch when they fit.
            size = min(remaining, max(1, budget * 3))

            def fragment(length):
                if offset == 0 and length == len(part.text):
                    return part
                return replace(part, start=part.start + offset,
                               end=part.start + offset + length,
                               text=part.text[offset:offset + length])

            candidate = fragment(size)
            if fits(group + [candidate]):
                length = size
            elif group:
                yield group
                emitted = True
                group = []
                continue
            else:
                if not fits([fragment(min(1, remaining))]):
                    if part.header:
                        part = replace(part, header="")
                        continue
                    raise ValueError("Evidence metadata exceeds the model context budget.")
                low, high = 1, size
                while low < high:
                    middle = (low + high + 1) // 2
                    if fits([fragment(middle)]):
                        low = middle
                    else:
                        high = middle - 1
                length = low
            if length < remaining:
                # Search only the bounded prefix, retaining boundary whitespace
                # in the preceding fragment so reconstruction is exact.
                prefix = part.text[offset:offset + length]
                boundary = next((m.end() for m in reversed(list(_BREAKS.finditer(prefix)))
                                 if m.end() >= length // 2), 0)
                if boundary:
                    length = boundary
            group.append(fragment(length))
            offset += length
            if not part.text:
                break
    if group or not emitted:
        yield group


class ContextOverflow(ValueError):
    """The runtime tokenizer consumed the space reserved for the response."""


def run_batches(parts, build, invoke, num_ctx, num_predict):
    """Retry a tokenizer underestimate in smaller windows, without losing a tail."""
    fixed = estimate(build([]))
    for group in batches(parts, build, num_ctx, num_predict):
        try:
            result = invoke(group)
        except ContextOverflow:
            budget = estimate(build(group)) - fixed
            if budget <= 1:
                raise
            yield from run_batches(group, build, invoke, fixed + budget // 2 + num_predict, num_predict)
        else:
            yield group, result
