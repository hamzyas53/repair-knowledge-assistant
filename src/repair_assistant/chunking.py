"""Split one normalized evidence body and count the exact text for each window."""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from repair_assistant.config import ChunkingConfig

TokenCounter = Callable[[str, bool], int]


@dataclass(frozen=True)
class Tokenizer:
    identity: str
    count: TokenCounter


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    text: str
    tokens: int


def normalize(text: str) -> str:
    lines = [re.sub(r"[^\S\n]+", " ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def offline_count(text: str, special: bool) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text)) + (2 if special else 0)


OFFLINE_TOKENIZER = Tokenizer("offline-word-punctuation-v1", offline_count)


def chunk_text(
    body: str, prefix: str, tokenizer: Tokenizer, settings: ChunkingConfig,
) -> Iterator[Window]:
    """Use word boundaries where possible and character boundaries for oversized words."""
    if not body:
        return
    if tokenizer.count(prefix, True) >= settings.max_tokens:
        raise ValueError("metadata prefix consumes the token budget")

    words = list(re.finditer(r"\S+", body))
    starts, ends = [w.start() for w in words], [w.end() for w in words]
    start = 0
    previous_end = 0
    while start < len(body):
        best = None
        for i in range(bisect_right(ends, previous_end), len(ends)):
            end = ends[i]
            text = prefix + body[start:end]
            tokens = tokenizer.count(text, True)
            if tokens > settings.max_tokens:
                break
            best = Window(start, end, text, tokens)

        if best is None:
            # Drop overlap when it blocks progress into an oversized word.
            if start < previous_end:
                start = previous_end
                while start < len(body) and body[start].isspace():
                    start += 1
                continue
            for end in range(start + 1, ends[bisect_right(ends, start)] + 1):
                text = prefix + body[start:end]
                tokens = tokenizer.count(text, True)
                if tokens > settings.max_tokens:
                    break
                best = Window(start, end, text, tokens)
            if best is None:
                raise ValueError("one character exceeds the remaining token budget")

        yield best
        previous_end = best.end
        if previous_end == len(body):
            return
        # Leave room for forward progress and keep a whole-word suffix if it fits.
        start = previous_end
        if settings.overlap_tokens:
            for i in range(bisect_left(starts, previous_end) - 1, -1, -1):
                candidate = starts[i]
                if candidate <= best.start:
                    break
                if tokenizer.count(body[candidate:previous_end], False) > settings.overlap_tokens:
                    break
                start = candidate
        while body[start].isspace():
            start += 1
