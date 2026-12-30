"""Answer depth is independent of whether a thinking model plans searches."""
from dataclasses import dataclass
import re

BRIEF = re.compile(r"\b(?:only|just|names alone|briefly|in brief|in one sentence|short answer)\b", re.I)


@dataclass(frozen=True)
class Budget:
    sources: int
    passages: int
    excerpts: int
    bytes: int
    sections: int


DEPTHS = {
    "brief": Budget(6, 3, 26, 4900, 0),
    "detailed": Budget(12, 12, 48, 7800, 8),
    "comprehensive": Budget(18, 16, 64, 11200, 11),
}


def answer_depth(question, depth):
    if depth not in DEPTHS:
        raise ValueError("Select brief, detailed or comprehensive depth.")
    return "brief" if BRIEF.search(question) else depth
