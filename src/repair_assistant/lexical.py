"""Small-corpus BM25 with exact, case-folded printer identifiers."""

import re
from collections.abc import Sequence

from repair_assistant.schemas import Chunk

TOKENIZER_ID = "printer-identifiers-v1"
BM25_PARAMETERS = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}
DASHES = str.maketrans(dict.fromkeys("‐‑‒–—−", "-"))
TERM = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")


def terms(text: str) -> list[str]:
    return TERM.findall(text.casefold().translate(DASHES))


def bm25_ranks(question: str, chunks: Sequence[Chunk]) -> list[tuple[str, float]]:
    query = terms(question)
    if not query:
        return []
    ordered = sorted(chunks, key=lambda chunk: chunk.chunk_id)
    tokenized = [
        terms(chunk.text + " " + " ".join(alias for group in chunk.model_aliases.values() for alias in group))
        for chunk in ordered
    ]
    keywords = set(query)
    if not any(keywords.intersection(tokens) for tokens in tokenized):
        return []
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as exc:
        raise RuntimeError("install the project's rank-bm25 dependency") from exc

    scores = BM25Okapi(tokenized, **BM25_PARAMETERS).get_scores(query)
    # BM25Okapi can give zero or negative scores to documents with real term matches.
    matching = [
        (chunk.chunk_id, float(score))
        for chunk, tokens, score in zip(ordered, tokenized, scores, strict=True)
        if keywords.intersection(tokens)
    ]
    return sorted(matching, key=lambda entry: (-entry[1], entry[0]))
