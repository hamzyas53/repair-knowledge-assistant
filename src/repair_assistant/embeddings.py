"""Validate embedding inputs and vectors without importing ML packages in core."""

import math
from collections.abc import Iterator, Sequence
from importlib.metadata import version
from typing import Protocol

from repair_assistant.chunking import Tokenizer
from repair_assistant.ingest import digest

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIMENSION = 384
BATCH_SIZE = 32


class Encoder(Protocol):
    model_id: str
    revision: str
    tokenizer: Tokenizer
    dimension: int
    max_tokens: int
    device: str
    implementation: str

    def encode_batch(self, texts: list[str]) -> Sequence[Sequence[float]]: ...


def normalize_vector(vector: Sequence[float], dimension: int) -> list[float]:
    if len(vector) != dimension:
        raise ValueError(f"expected {dimension} embedding dimensions, got {len(vector)}")
    values = [float(value) for value in vector]
    if not all(map(math.isfinite, values)):
        raise ValueError("embedding contains a non-finite value")
    norm = math.hypot(*values)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("embedding norm must be finite and nonzero")
    return [value / norm for value in values]


def encode_batches(
    encoder: Encoder, texts: Sequence[str],
) -> Iterator[tuple[int, list[list[float]]]]:
    for start in range(0, len(texts), BATCH_SIZE):
        batch = list(texts[start:start + BATCH_SIZE])
        for text in batch:
            if not text.strip():
                raise ValueError("embedding input must contain text")
            if encoder.tokenizer.count(text, True) > encoder.max_tokens:
                raise ValueError(f"embedding input exceeds {encoder.max_tokens} tokens")
        raw = encoder.encode_batch(batch)
        if len(raw) != len(batch):
            raise ValueError("encoder returned an unexpected batch length")
        yield start, [normalize_vector(vector, encoder.dimension) for vector in raw]


class MiniLMEncoder:
    """Explicitly construct this adapter inside the eligible hosted runtime."""

    model_id = MODEL_ID
    revision = MODEL_REVISION
    dimension = DIMENSION
    max_tokens = 256

    def __init__(self, device: str = "cpu") -> None:
        try:
            from sentence_transformers import SentenceTransformer
            from tokenizers import Tokenizer as FastTokenizer
        except ImportError as exc:
            raise ValueError("install the hosted ML dependencies in the notebook first") from exc

        self.device = device
        self.implementation = "/".join(
            f"{name}={version(name)}" for name in ("sentence-transformers", "transformers", "torch")
        )
        self._model = SentenceTransformer(
            self.model_id, revision=self.revision, device=device, token=False,
            model_kwargs={"use_safetensors": True}, trust_remote_code=False,
        )
        if self._model.get_sentence_embedding_dimension() != self.dimension:
            raise ValueError("unexpected MiniLM output dimension")
        if self._model.max_seq_length != self.max_tokens:
            raise ValueError("unexpected MiniLM sequence limit")
        fast = FastTokenizer.from_str(self._model.tokenizer.backend_tokenizer.to_str())
        fast.no_truncation()
        fast.no_padding()
        name = f"{self.model_id}@{self.revision}/tokenizers-{version('tokenizers')}"
        self.tokenizer = Tokenizer(
            identity=f"{name}/{digest(fast.to_str().encode())}",
            count=lambda text, special: len(fast.encode(text, add_special_tokens=special).ids),
        )

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts, batch_size=BATCH_SIZE, prompt="", convert_to_numpy=True, show_progress_bar=False,
        )
        return vectors.tolist()
