"""Bounded, explicitly hosted cross-encoder scoring."""

import math
from collections.abc import Sequence
from typing import Protocol

from repair_assistant.config import FUSION_K

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
PAIR_LIMIT = 512
RERANK_BATCH = 8


class Reranker(Protocol):
    def score(self, question: str, passages: Sequence[str]) -> Sequence[float]: ...


class RerankFailure(RuntimeError):
    pass


def rerank_scores(reranker: Reranker, question: str, passages: Sequence[str]) -> list[float]:
    if len(passages) > FUSION_K:
        raise RerankFailure(f"reranker accepts at most {FUSION_K} candidates")
    if not passages:
        return []
    try:
        scores = [float(score) for score in reranker.score(question, passages)]
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise RerankFailure(f"cross-encoder scoring failed ({type(exc).__name__}): {exc}") from exc
    if len(scores) != len(passages) or not all(map(math.isfinite, scores)):
        raise RerankFailure("cross-encoder returned an invalid score count or non-finite score")
    return scores


class CrossEncoderReranker:
    """Use only in the eligible hosted notebook."""

    def __init__(self, device: str = "cpu") -> None:
        if device not in ("cpu", "cuda"):
            raise ValueError("unsupported reranker device")
        self.device = device
        self._model = None
        self._identity = None

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        if len(passages) > FUSION_K:
            raise ValueError(f"reranker accepts at most {FUSION_K} candidates")
        if not passages:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder
            from torch.nn import Identity

            if self.device == "cuda":
                from torch import cuda

                if not cuda.is_available():
                    raise ValueError("requested cross-encoder CUDA device is unavailable")
            model = CrossEncoder(
                RERANK_MODEL, revision=RERANK_REVISION, device=self.device, token=False,
                trust_remote_code=False, max_length=PAIR_LIMIT, model_kwargs={"use_safetensors": True},
            )
            if (
                model.max_length != PAIR_LIMIT or model.config.max_position_embeddings != PAIR_LIMIT
                or model.config.num_labels != 1
            ):
                raise ValueError("unexpected cross-encoder pair limit or output shape")
            self._model, self._identity = model, Identity()

        pairs = [(question, passage) for passage in passages]
        for query, passage in pairs:
            encoded = self._model.tokenizer(query, passage, add_special_tokens=True, truncation=False, verbose=False)
            if len(encoded["input_ids"]) > PAIR_LIMIT:
                raise ValueError(f"query/chunk pair exceeds {PAIR_LIMIT} cross-encoder tokens")
        scores = self._model.predict(
            pairs, batch_size=RERANK_BATCH, activation_fn=self._identity, apply_softmax=False,
            convert_to_numpy=True, show_progress_bar=False,
        )
        return scores.tolist()
