"""Dense, fused and reranked retrieval over the same model-filtered candidates."""

import json
import math
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

from pydantic import Field

from repair_assistant.config import (
    CHANNEL_K,
    FINAL_K,
    FUSION_K,
    RETRIEVAL_MODES,
    RRF_CONSTANT,
    RetrievalMode,
    load_config,
    within_root,
)
from repair_assistant.dataset import read_jsonl
from repair_assistant.embeddings import Encoder, encode_batches, normalize_vector
from repair_assistant.ingest import atomic_write, digest, json_bytes
from repair_assistant.lexical import bm25_ranks
from repair_assistant.rerank import Reranker, RerankFailure, rerank_scores
from repair_assistant.schemas import Chunk, Contract, Question
from repair_assistant.vector_store import DenseIndex, model_field


class Hit(Contract):
    rank: int = Field(ge=1)
    cosine_similarity: float
    chunk: Chunk


class RankedCandidate(Contract):
    rank: int
    chunk_id: str
    score: float


class RankingTrace(Contract):
    filtered_count: int = 0
    dense: list[RankedCandidate] = Field(default_factory=list)
    bm25: list[RankedCandidate] = Field(default_factory=list)
    rrf: list[RankedCandidate] = Field(default_factory=list)
    reranker: list[RankedCandidate] = Field(default_factory=list)
    candidate_ids: list[str] = Field(default_factory=list)
    final_ids: list[str] = Field(default_factory=list)
    duration_ms: dict[str, float] = Field(default_factory=dict)


class SearchResult(Contract):
    run_id: str
    duration_ms: float
    index_fingerprint: str
    device: str
    model_id: str | None = None
    status: Literal["ok", "no_results", "unknown_model", "ambiguous_model"]
    model_options: list[str] = Field(default_factory=list)
    hits: list[Hit] = Field(default_factory=list)
    mode: RetrievalMode = "dense"
    ranking: RankingTrace | None = None


class ModelFilterError(ValueError):
    pass


def rank_entries(scored: list[tuple[str, float]]) -> list[RankedCandidate]:
    return [RankedCandidate(rank=i, chunk_id=chunk_id, score=score)
            for i, (chunk_id, score) in enumerate(scored, 1)]


def reciprocal_rank_fusion(*rankings: list[str]) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, chunk_id in enumerate(ranking, 1):
            if chunk_id not in seen:
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (RRF_CONSTANT + rank)
                seen.add(chunk_id)
    return sorted(scores.items(), key=lambda entry: (-entry[1], entry[0]))


def normalized_alias(text: str) -> str:
    return " ".join(text.casefold().split())


def model_matches(models: dict[str, set[str]], supplied: str) -> list[str]:
    key = normalized_alias(supplied)
    if not key:
        return []
    canonical = sorted(model_id for model_id in models if normalized_alias(model_id) == key)
    return canonical or sorted(
        model_id for model_id, aliases in models.items()
        if any(normalized_alias(alias) == key for alias in aliases)
    )


def search(
    index: DenseIndex, encoder: Encoder, question: str, model: str | None = None, top_k: int = FINAL_K,
    *, mode: RetrievalMode = "dense", reranker: Reranker | None = None,
) -> SearchResult:
    began = perf_counter()
    fingerprint = index.manifest.fingerprint
    config = index.manifest.config
    if (
        config.model_id != encoder.model_id or config.model_revision != encoder.revision
        or config.tokenizer != encoder.tokenizer.identity or config.dimension != encoder.dimension
        or config.max_tokens != encoder.max_tokens or config.implementation != encoder.implementation
    ):
        raise ValueError("search encoder does not match the open index")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if mode not in RETRIEVAL_MODES or (mode != "dense" and top_k != FINAL_K):
        raise ValueError("unsupported retrieval mode or hybrid top_k; hybrid retrieval uses five final hits")
    if (mode == "hybrid_rerank") != (reranker is not None):
        raise ValueError("a reranker is required exclusively for hybrid_rerank mode")
    if len(question) > 8_192:
        raise ValueError("question exceeds the character limit")
    question = " ".join(question.split())
    if not question:
        raise ValueError("question must contain text")
    if encoder.tokenizer.count(question, True) > encoder.max_tokens:
        raise ValueError(f"question exceeds {encoder.max_tokens} encoder tokens")
    model_id = None
    options = []
    hits = []
    trace = RankingTrace()
    if model is not None:
        options = model_matches(index.models, model)
        if len(options) == 1:
            model_id = options[0]
    if model is not None and model_id is None:
        status = "ambiguous_model" if options else "unknown_model"
    else:
        hits = ranked_hits(index, encoder, question, model_id, top_k, mode, reranker, trace)
        status = "ok" if hits else "no_results"
    return SearchResult(
        run_id=uuid4().hex, duration_ms=round((perf_counter() - began) * 1_000, 3),
        index_fingerprint=fingerprint, device=encoder.device, model_id=model_id, status=status,
        model_options=options if model_id is None else [],
        hits=hits, mode=mode, ranking=trace,
    )


def ranked_hits(
    index: DenseIndex, encoder: Encoder, question: str, model_id: str | None, top_k: int,
    mode: RetrievalMode, reranker: Reranker | None, trace: RankingTrace,
) -> list[Hit]:
    filters = {"where": {model_field(model_id): True}} if model_id else {}
    started = perf_counter()
    rows = index.collection.get(include=["embeddings", "documents", "metadatas"], **filters)
    trace.duration_ms["model_filter"] = round((perf_counter() - started) * 1000, 3)
    trace.filtered_count = len(rows["ids"])
    if not rows["ids"]:
        return []

    # shortcut: score all filtered vectors for a small corpus, add bounded ANN candidates at scale.
    started = perf_counter()
    _, vectors = next(encode_batches(encoder, [question]))
    query = vectors[0]
    chunks: dict[str, Chunk] = {}
    dense_scores: dict[str, float] = {}
    for chunk_id, raw, text, metadata in zip(
        rows["ids"], rows["embeddings"], rows["documents"], rows["metadatas"], strict=True,
    ):
        chunk = Chunk.model_validate(json.loads(metadata["ref"]) | {"text": text})
        if chunk.chunk_id != chunk_id or chunk_id in chunks:
            raise ValueError("stored evidence contains an inconsistent or duplicate ID")
        if model_id and model_id not in chunk.model_ids:
            raise ModelFilterError("stored evidence disagrees with the requested model")
        candidate = normalize_vector(raw, encoder.dimension)
        dense_scores[chunk_id] = min(1.0, max(-1.0, math.fsum(
            a * b for a, b in zip(query, candidate, strict=True)
        )))
        chunks[chunk_id] = chunk
    dense = sorted(dense_scores.items(), key=lambda entry: (-entry[1], entry[0]))
    trace.duration_ms["dense"] = round((perf_counter() - started) * 1000, 3)
    dense = dense[:top_k if mode == "dense" else CHANNEL_K]
    trace.dense = rank_entries(dense)
    candidates = dense
    if mode != "dense":
        started = perf_counter()
        lexical = bm25_ranks(question, list(chunks.values()))[:CHANNEL_K]
        trace.duration_ms["bm25"] = round((perf_counter() - started) * 1000, 3)
        trace.bm25 = rank_entries(lexical)
        started = perf_counter()
        candidates = reciprocal_rank_fusion(
            [chunk_id for chunk_id, _ in dense], [chunk_id for chunk_id, _ in lexical],
        )[:FUSION_K]
        trace.duration_ms["rrf"] = round((perf_counter() - started) * 1000, 3)
        trace.rrf = rank_entries(candidates)

    trace.candidate_ids = [chunk_id for chunk_id, _ in candidates]
    if reranker is not None:
        started = perf_counter()
        scores = rerank_scores(reranker, question, [chunks[chunk_id].text for chunk_id in trace.candidate_ids])
        candidates = sorted(
            zip(trace.candidate_ids, scores, strict=True), key=lambda entry: (-entry[1], entry[0]),
        )
        trace.duration_ms["reranker"] = round((perf_counter() - started) * 1000, 3)
        trace.reranker = rank_entries(candidates)
    trace.final_ids = [chunk_id for chunk_id, _ in candidates[:top_k]]
    return [Hit(rank=i, cosine_similarity=dense_scores[chunk_id], chunk=chunks[chunk_id])
            for i, chunk_id in enumerate(trace.final_ids, 1)]


def score_dev(
    root: Path, index: DenseIndex, encoder: Encoder, *, mode: RetrievalMode = "dense",
    reranker: Reranker | None = None, expected_dev_sha256: str | None = None,
) -> tuple[dict, bytes]:
    config = load_config(root)
    questions = [
        q for q in read_jsonl(within_root(root, config.questions), Question) if q.split == "dev"
    ]
    if len(questions) != 12 or sum(q.expected_answerable for q in questions) != 9:
        raise ValueError("expected the frozen dev split with 12 cases and 9 answerable questions")
    if len({q.question_id for q in questions}) != len(questions):
        raise ValueError("duplicate question in the dev split")
    dev_sha256 = digest(json_bytes([q.model_dump() for q in questions]))
    if expected_dev_sha256 is not None and dev_sha256 != expected_dev_sha256:
        raise ValueError("dev questions differ from the measured dense baseline")

    rows = []
    for question in questions:
        began = perf_counter()
        try:
            result = search(index, encoder, question.question, model=question.model_id,
                            mode=mode, reranker=reranker)
            row = result.model_dump(exclude={"hits"})
            result_hits = result.hits
        except (ModelFilterError, RerankFailure) as exc:
            row = {
                "run_id": uuid4().hex, "duration_ms": round((perf_counter() - began) * 1000, 3),
                "index_fingerprint": index.manifest.fingerprint, "device": encoder.device,
                "mode": mode, "status": "model_filter_failure" if isinstance(exc, ModelFilterError) else "rerank_failure",
                "model_id": question.model_id, "ranking": None, "error_class": type(exc).__name__,
            }
            result_hits = []
        gold = {key.identity() for key in question.gold_evidence_keys}
        retrieved = {hit.chunk.identity() for hit in result_hits}
        matched = len(retrieved & gold)
        row.update(
            question_id=question.question_id, expected_answerable=question.expected_answerable,
            category=question.category,
            gold=[key.model_dump() for key in question.gold_evidence_keys],
            hits=[{
                "rank": hit.rank, "cosine_similarity": hit.cosine_similarity,
                "chunk_id": hit.chunk.chunk_id, "source_id": hit.chunk.source_id,
                "evidence_key": hit.chunk.evidence_key, "physical_page": hit.chunk.physical_page,
                "ticket_id": hit.chunk.ticket_id,
            } for hit in result_hits],
            hit_at_5=bool(matched) if gold else None,
            recall_at_5=matched / len(gold) if gold else None,
        )
        rows.append(row)
        if row["status"] == "rerank_failure":
            break

    scored = [row for row in rows if row["expected_answerable"]]
    failures = [row for row in rows if row["status"] in {"model_filter_failure", "rerank_failure"}]
    stage_values: dict[str, list[float]] = {}
    for row in rows:
        for stage, milliseconds in (row.get("ranking") or {}).get("duration_ms", {}).items():
            stage_values.setdefault(stage, []).append(milliseconds)
    hits = sum(row["hit_at_5"] for row in scored)
    recall_sum = math.fsum(row["recall_at_5"] for row in scored)
    payload = b"".join(json_bytes(row) for row in rows)
    report = {
        "run_id": uuid4().hex, "split": "dev", "cases": len(questions), "top_k": FINAL_K, "mode": mode,
        "evaluated_cases": len(rows), "status": "failed" if failures else "ok",
        "answerable_denominator": 9, "unanswerable_descriptive_only": 3,
        "hit_at_5_numerator": hits if not failures else None, "hit_at_5": hits / 9 if not failures else None,
        "recall_at_5_sum": recall_sum if not failures else None, "recall_at_5": recall_sum / 9 if not failures else None,
        "index_fingerprint": index.manifest.fingerprint, "corpus_fingerprint": index.manifest.config.corpus_fingerprint,
        "device": encoder.device, "retrieval_sha256": digest(payload),
        "dev_sha256": dev_sha256,
        "mean_query_ms": math.fsum(row["duration_ms"] for row in rows) / len(rows),
        "stage_mean_ms": {stage: math.fsum(values) / len(values) for stage, values in stage_values.items()},
        "model_filter_failures": [row["question_id"] for row in rows if row["status"] == "model_filter_failure"],
        "retrieval_failures": [{"question_id": row["question_id"], "status": row["status"]} for row in failures],
        "missing_hits": [row["question_id"] for row in scored
                         if row["status"] not in {"model_filter_failure", "rerank_failure"} and not row["hit_at_5"]],
        "paraphrase_examples": [
            {"question_id": row["question_id"], "hit_at_5": row["hit_at_5"],
             "evidence_keys": [hit["evidence_key"] for hit in row["hits"]]}
            for row in scored if row["category"] == "paraphrased_symptom"
        ],
    }
    return report, payload


def evaluate_dev(
    root: Path, index: DenseIndex, encoder: Encoder, *, mode: RetrievalMode = "dense",
    reranker: Reranker | None = None,
) -> dict:
    report, payload = score_dev(root, index, encoder, mode=mode, reranker=reranker)
    directory = within_root(root, "artifacts/index")
    suffix = "" if mode == "dense" else f"_{mode}"
    atomic_write(directory / f"dev_retrieval{suffix}.jsonl", payload)
    atomic_write(directory / f"dev_report{suffix}.json", json_bytes(report))
    return report
