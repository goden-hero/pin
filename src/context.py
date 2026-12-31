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


def batches(parts, build, num_ctx, num_predict, *, sources=()):
    """Yield evidence lists whose fully built messages fit the input budget.

    Oversize text is split at paragraph, sentence, line or word boundaries,
    falling back to Unicode code points. Every character and source offset is
    retained. If a table header and row cannot share a window, emit the
    header separately using its verified position in the original source.
    Other fixed metadata that cannot fit raises ValueError rather than silently
    removing context. An empty input yields one empty batch.
    """
    budget = num_ctx - num_predict
    if budget <= 0 or estimate(build([])) > budget:
        raise ValueError("Fixed prompt exceeds the model context budget.")

    def fits(items):
        return estimate(build(items)) <= budget

    # Probe runs of complete evidence first. Rendering the entire prompt for
    # every row of a long table is needlessly quadratic within each window.
    items = list(parts)
    if not items:
        yield []
        return
    index = 0
    headers = set()
    while index < len(items):
        high = index
        total = 0
        while high < len(items) and total + len(items[high].text) <= budget * 3:
            total += len(items[high].text)
            high += 1
        low = index
        if high > index and fits(items[index:high]):
            low = high
        while low < high:
            mid = (low + high + 1) // 2
            if fits(items[index:mid]):
                low = mid
            else:
                high = mid - 1
        if low > index:
            yield items[index:low]
            index = low
            continue

        # Only an individual passage that cannot fit by itself is divided.
        part = items[index]
        offset = 0
        while offset < len(part.text) or not part.text:
            remaining = len(part.text) - offset

            def fragment(length):
                return replace(part, start=part.start + offset,
                               end=part.start + offset + length,
                               text=part.text[offset:offset + length])

            if not fits([fragment(min(1, remaining))]):
                if part.header and sources:
                    text = sources[part.source - 1]["text"]
                    pos = text.rfind(part.header, 0, part.start)
                    if pos < 0:
                        raise ValueError("Cannot locate table header in this source.")
                    key = part.source, pos
                    if key not in headers:
                        header = replace(part, start=pos, end=pos + len(part.header),
                                         text=part.header, header="")
                        yield from batches([header], build, num_ctx, num_predict)
                        headers.add(key)
                    part = replace(part, header="")
                    continue
                raise ValueError("Evidence metadata exceeds the model context budget.")
            low, high = min(1, remaining), min(remaining, budget * 3)
            while low < high:
                middle = (low + high + 1) // 2
                if fits([fragment(middle)]):
                    low = middle
                else:
                    high = middle - 1
            length = low
            if length < remaining:
                prefix = part.text[offset:offset + length]
                boundary = next((m.end() for m in reversed(list(_BREAKS.finditer(prefix)))
                                 if m.end() >= length // 2), 0)
                if boundary:
                    length = boundary
            yield [fragment(length)]
            offset += length
            if not part.text:
                break
        index += 1


class ContextOverflow(ValueError):
    """The runtime tokenizer consumed the space reserved for the response."""


def run_batches(parts, build, invoke, num_ctx, num_predict, *, sources=()):
    """Retry a tokenizer underestimate in smaller windows, without losing a tail."""
    fixed = estimate(build([]))
    for group in batches(parts, build, num_ctx, num_predict, sources=sources):
        try:
            result = invoke(group)
        except ContextOverflow:
            budget = estimate(build(group)) - fixed
            if budget <= 1:
                raise
            yield from run_batches(group, build, invoke, fixed + budget // 2 + num_predict,
                                   num_predict, sources=sources)
        else:
            yield group, result
