import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from repair_assistant.chunking import OFFLINE_TOKENIZER, Tokenizer
from repair_assistant.cli import main
from repair_assistant.comparison import compare_dev
from repair_assistant.config import RETRIEVAL_MODES
from repair_assistant.embeddings import MiniLMEncoder, encode_batches, normalize_vector
from repair_assistant.ingest import build_corpus, digest, json_bytes
from repair_assistant.lexical import bm25_ranks, terms
from repair_assistant.rerank import (
    PAIR_LIMIT,
    RERANK_BATCH,
    RERANK_REVISION,
    CrossEncoderReranker,
    RerankFailure,
    rerank_scores,
)
from repair_assistant.retrieval import evaluate_dev, reciprocal_rank_fusion, search
from repair_assistant.schemas import Chunk
from repair_assistant.vector_store import build_index, chunk_metadata, model_field, open_index

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class FakeEncoder:
    model_id = "unit-test"
    revision: str = "1"
    tokenizer: Tokenizer = OFFLINE_TOKENIZER
    dimension: int = 3
    max_tokens: int = 256
    device = "fake"
    implementation = "fake-v1"
    calls: int = 0

    def encode_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[3.0, 0.0, 0.0] if "X17" in text else [0.0, 2.0, 0.0] for text in texts]


class FakeCollection:
    def __init__(self, metadata, configuration):
        self.metadata = metadata
        self.configuration = configuration
        self.rows = {}
        self.filters = []

    def add(self, *, ids, embeddings, documents, metadatas):
        for row_id, vector, text, meta in zip(ids, embeddings, documents, metadatas, strict=True):
            assert row_id not in self.rows
            assert all(type(value) in (bool, str) for value in meta.values())
            self.rows[row_id] = (vector, text, meta)

    def count(self):
        return len(self.rows)

    def get(self, *, include, where=None):
        assert set(include) == {"embeddings", "documents", "metadatas"}
        self.filters.append(where)
        ids, embeddings, documents, metadata = [], [], [], []
        for row_id, (vector, text, meta) in reversed(self.rows.items()):
            if where and not all(meta.get(key) == value for key, value in where.items()):
                continue
            ids.append(row_id)
            embeddings.append(vector)
            documents.append(text)
            metadata.append(meta)
        return {"ids": ids, "embeddings": embeddings, "documents": documents, "metadatas": metadata}


@pytest.fixture
def fake_client_factory():
    collections = {}

    class Client:
        def create_collection(self, name, *, embedding_function, configuration, metadata):
            assert embedding_function is None and name not in collections
            collections[name] = FakeCollection(metadata, configuration)
            return collections[name]

        def get_collection(self, name, *, embedding_function):
            assert embedding_function is None
            return collections[name]

    return lambda _: Client()


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    shutil.copytree(ROOT / "data/synthetic", tmp_path / "data/synthetic")
    shutil.copyfile(ROOT / "data/sources.json", tmp_path / "data/sources.json")
    build_corpus(tmp_path)
    return tmp_path


@pytest.fixture
def indexed(corpus, fake_client_factory):
    encoder = FakeEncoder()
    manifest = build_index(corpus, encoder, client_factory=fake_client_factory)
    index = open_index(corpus, encoder, client_factory=fake_client_factory)
    return encoder, manifest, index


def test_explicit_model_filter_ranking_and_stable_ties(indexed) -> None:
    encoder, _, index = indexed
    assert index.code_models["X17"] == {"FIC-LARK-220", "FIC-MICA-410", "FIC-WREN-630"}
    result = search(index, encoder, " X17 ", "  lark   220 ")
    assert result.status == "ok" and result.model_id == "FIC-LARK-220"
    assert [hit.rank for hit in result.hits] == [1, 2, 3, 4, 5]
    assert all("FIC-LARK-220" in hit.chunk.model_ids for hit in result.hits)
    assert result.hits[0].cosine_similarity == 1.0
    tied = [hit.chunk.chunk_id for hit in result.hits if hit.cosine_similarity == 1]
    assert tied == sorted(tied)
    assert index.collection.filters == [{model_field("FIC-LARK-220"): True}]
    assert len(search(index, encoder, "X17", top_k=1).hits) == 1


def test_multi_model_metadata_matches_either_model(indexed) -> None:
    encoder, _, index = indexed
    row_id, (_, text, metadata) = next(iter(index.collection.rows.items()))
    chunk = Chunk.model_validate(json.loads(metadata["ref"]) | {"text": text})
    chunk.model_ids = ["FIC-LARK-220", "FIC-MICA-410"]
    index.collection.rows[row_id] = ([1.0, 0.0, 0.0], text, chunk_metadata(chunk))
    for model_id in chunk.model_ids:
        result = search(index, encoder, "X17", model_id, top_k=100)
        assert row_id in {hit.chunk.chunk_id for hit in result.hits}


def test_model_errors_do_not_embed_or_substitute(indexed) -> None:
    encoder, _, index = indexed
    initial_calls = encoder.calls
    assert search(index, encoder, "X17", "lark 221").status == "unknown_model"
    index.models["FIC-LARK-220"].add("shared")
    index.models["FIC-MICA-410"].add("Shared")
    result = search(index, encoder, "X17", "shared")
    assert result.status == "ambiguous_model"
    assert result.model_options == ["FIC-LARK-220", "FIC-MICA-410"]
    assert not result.hits and encoder.calls == initial_calls


def test_reopen_duplicate_and_stale_index(corpus, indexed, fake_client_factory) -> None:
    encoder, manifest, index = indexed
    assert index.collection.count() == 72
    assert build_index(corpus, encoder, client_factory=fake_client_factory) == manifest
    assert encoder.calls == 3
    stale = FakeEncoder(revision="2")
    with pytest.raises(ValueError, match="stale index fingerprint"):
        open_index(corpus, stale, client_factory=fake_client_factory)
    with pytest.raises(ValueError, match="stale index fingerprint"):
        build_index(corpus, stale, client_factory=fake_client_factory)
    replacement = build_index(corpus, stale, rebuild=True, client_factory=fake_client_factory)
    assert replacement.collection != manifest.collection and replacement.chunks == 72
    assert open_index(corpus, stale, client_factory=fake_client_factory).manifest == replacement
    assert index.collection.count() == 72


def test_changed_source_and_tokenizer_are_rejected(corpus, indexed, fake_client_factory) -> None:
    encoder, _, _ = indexed
    changed = FakeEncoder(tokenizer=Tokenizer("different", OFFLINE_TOKENIZER.count))
    with pytest.raises(ValueError, match="corpus tokenizer differs"):
        open_index(corpus, changed, client_factory=fake_client_factory)
    path = corpus / "data/synthetic/tickets.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="approved source changed"):
        open_index(corpus, encoder, client_factory=fake_client_factory)


def test_duplicate_payload_ids_are_rejected(corpus, fake_client_factory) -> None:
    path = corpus / "artifacts/corpus/chunks.jsonl"
    rows = path.read_bytes().splitlines()
    rows[-1] = rows[0]
    payload = b"\n".join(rows) + b"\n"
    path.write_bytes(payload)
    manifest = path.with_name("manifest.json")
    manifest.write_text(json.dumps(json.loads(manifest.read_bytes()) | {"chunks_sha256": digest(payload)}))
    with pytest.raises(ValueError, match="duplicate corpus chunk IDs"):
        build_index(corpus, FakeEncoder(), client_factory=fake_client_factory)


def test_empty_candidates_and_invalid_query(indexed) -> None:
    encoder, _, index = indexed
    index.collection.rows.clear()
    assert search(index, encoder, "X17", "Lark 220").status == "no_results"
    for question, top_k, expected in (
        (" ", 5, "contain text"), ("a " * 300, 5, "encoder tokens"), ("X17", 0, "positive integer"),
    ):
        with pytest.raises(ValueError, match=expected):
            search(index, encoder, question, top_k=top_k)


def test_metric_and_writer_lock_are_checked(corpus, indexed, fake_client_factory) -> None:
    encoder, _, index = indexed
    index.collection.configuration["hnsw"]["space"] = "l2"
    with pytest.raises(ValueError, match="configuration"):
        open_index(corpus, encoder, client_factory=fake_client_factory)
    (corpus / "artifacts/index/.build.lock").touch()
    with pytest.raises(ValueError, match="writer lock"):
        build_index(corpus, encoder, rebuild=True, client_factory=fake_client_factory)


@pytest.mark.parametrize(("vector", "error"), [
    ([1.0], "dimensions"), ([0.0, 0.0], "nonzero"), ([1.0, float("nan")], "non-finite"),
    ([1.0, float("inf")], "non-finite"),
])
def test_bad_vectors(vector, error) -> None:
    with pytest.raises(ValueError, match=error):
        normalize_vector(vector, 2)


def test_embedding_batches_and_preflight_length() -> None:
    encoder = FakeEncoder()
    results = list(encode_batches(encoder, ["X17"] * 65))
    assert [(start, len(vectors)) for start, vectors in results] == [(0, 32), (32, 32), (64, 1)]
    assert results[0][1][0] == [1.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="exceeds 256"):
        list(encode_batches(encoder, ["X17 " * 300]))
    assert encoder.calls == 3


def test_dev_metrics_exclude_holdout_and_unanswerable(corpus, indexed) -> None:
    encoder, _, index = indexed
    path = corpus / "data/evaluation/questions.jsonl"
    path.parent.mkdir()
    shutil.copyfile(ROOT / "data/evaluation/questions.jsonl", path)
    report = evaluate_dev(corpus, index, encoder)
    rows = [
        json.loads(line) for line in (corpus / "artifacts/index/dev_retrieval.jsonl").read_bytes().splitlines()
    ]
    assert [row["question_id"] for row in rows] == [f"Q-{i:02}" for i in range(1, 13)]
    assert report["answerable_denominator"] == 9 and report["unanswerable_descriptive_only"] == 3
    assert all(r["hit_at_5"] is None and r["recall_at_5"] is None for r in rows[9:])
    assert sum(r["hit_at_5"] for r in rows[:9]) / 9 == report["hit_at_5"]
    assert sum(r["recall_at_5"] for r in rows[:9]) / 9 == pytest.approx(report["recall_at_5"])

    questions = [json.loads(line) for line in path.read_bytes().splitlines()]
    returned = search(index, encoder, questions[0]["question"], questions[0]["model_id"]).hits[0].chunk
    questions[0]["gold_evidence_keys"] = [
        {"source_id": returned.source_id, "physical_page": returned.physical_page,
         "ticket_id": returned.ticket_id},
        {"source_id": "synthetic-manual-mica", "physical_page": 1},
    ]
    path.write_text("\n".join(map(json.dumps, questions)) + "\n", encoding="utf-8")
    evaluate_dev(corpus, index, encoder)
    first = json.loads((corpus / "artifacts/index/dev_retrieval.jsonl").read_bytes().splitlines()[0])
    assert first["hit_at_5"] is True and first["recall_at_5"] == 0.5


def test_cli_requires_hosted_opt_in(capsys) -> None:
    assert main(["build-index"]) == 1
    assert "eligible notebook" in json.loads(capsys.readouterr().err)["error"]


class FakeReranker:
    def __init__(self):
        self.calls = []

    def score(self, question, passages):
        self.calls.append((question, passages))
        return list(range(len(passages)))


def test_lexical_tokenizer_preserves_codes_and_model_numbers() -> None:
    assert terms("E17, e170; FiC‑LARK‑220 and p.n-42/B.") == [
        "e17", "e170", "fic-lark-220", "and", "p.n-42/b",
    ]


def test_bm25_excludes_no_overlap_even_with_a_zero_weight_match(indexed) -> None:
    encoder, _, index = indexed
    reference = search(index, encoder, "X17").hits[0].chunk
    first = reference.model_copy(update={"chunk_id": "code-short", "text": "E17 PN-12/A", "model_aliases": {}})
    second = reference.model_copy(update={"chunk_id": "code-long", "text": "E170 PN-12/B", "model_aliases": {}})
    assert bm25_ranks("e17", [second, first]) == [("code-short", pytest.approx(0.0))]
    assert [key for key, _ in bm25_ranks("pn-12/b", [second, first])] == ["code-long"]
    assert bm25_ranks("E1", [first, second]) == []
    assert bm25_ranks("E17", []) == []


def test_fusion_uses_reciprocals_dedupes_and_breaks_ties() -> None:
    result = reciprocal_rank_fusion(["a", "b", "a"], ["b", "a", "c"])
    assert [key for key, _ in result] == ["a", "b", "c"]
    assert [score for _, score in result] == pytest.approx([1 / 61 + 1 / 62, 1 / 61 + 1 / 62, 1 / 63])
    assert reciprocal_rank_fusion([], []) == []


def test_modes_use_same_filtered_ids_and_bounded_reranking(indexed) -> None:
    encoder, _, index = indexed
    expected_model = "FIC-LARK-220"
    scorer = FakeReranker()
    results = [
        search(index, encoder, "Lark 220 X17", "lark 220", mode=mode,
               reranker=scorer if mode == "hybrid_rerank" else None)
        for mode in RETRIEVAL_MODES
    ]
    dense, hybrid, reranked = results
    for result in results:
        assert result.model_id == expected_model and len(result.hits) == 5
        assert all(expected_model in hit.chunk.model_ids for hit in result.hits)
        assert result.ranking.final_ids == [hit.chunk.chunk_id for hit in result.hits]
        assert len(set(result.ranking.final_ids)) == 5
    assert index.collection.filters == [{model_field(expected_model): True}] * 3
    assert len(hybrid.ranking.dense) == len(hybrid.ranking.bm25) == 15
    assert len(hybrid.ranking.candidate_ids) <= 20
    assert reranked.ranking.candidate_ids == hybrid.ranking.candidate_ids
    assert reranked.ranking.final_ids == list(reversed(hybrid.ranking.candidate_ids[-5:]))
    assert len(scorer.calls[0][1]) == len(hybrid.ranking.candidate_ids)
    assert {"dense", "model_filter", "bm25", "rrf", "reranker"} <= reranked.ranking.duration_ms.keys()
    assert dense.ranking.final_ids == [entry.chunk_id for entry in dense.ranking.dense]
    assert search(index, encoder, "Lark 220 X17", expected_model, mode="hybrid").ranking.final_ids == hybrid.ranking.final_ids


def test_hybrid_search_handles_no_term_match_and_empty_candidates(indexed) -> None:
    encoder, _, index = indexed
    hybrid = search(index, encoder, "unfindablezz", mode="hybrid")
    assert not hybrid.ranking.bm25
    assert hybrid.ranking.final_ids == [candidate.chunk_id for candidate in hybrid.ranking.dense[:5]]
    index.collection.rows.clear()
    scorer = FakeReranker()
    result = search(index, encoder, "X17", mode="hybrid_rerank", reranker=scorer)
    assert result.status == "no_results" and not result.hits and not scorer.calls


def test_small_union_and_cross_encoder_ties_stay_stable(indexed) -> None:
    encoder, _, index = indexed
    index.collection.rows = dict(list(index.collection.rows.items())[:2])
    scorer = SimpleNamespace(score=lambda query, passages: [0.7] * len(passages))
    result = search(index, encoder, "X17", mode="hybrid_rerank", reranker=scorer)
    assert len(result.hits) == len(result.ranking.candidate_ids) == 2
    assert result.ranking.final_ids == sorted(index.collection.rows)


@pytest.mark.parametrize("kwargs", [
    {"mode": "invalid"}, {"mode": "hybrid", "top_k": 4}, {"mode": "hybrid_rerank"},
    {"mode": "hybrid", "reranker": FakeReranker()},
])
def test_unsupported_modes_do_not_fall_back(indexed, kwargs) -> None:
    encoder, _, index = indexed
    with pytest.raises(ValueError, match="unsupported|reranker"):
        search(index, encoder, "X17", **kwargs)


@pytest.mark.parametrize("scores", [[], [float("nan")]])
def test_invalid_reranker_scores_fail(scores) -> None:
    with pytest.raises(RerankFailure, match="invalid score"):
        rerank_scores(SimpleNamespace(score=lambda *_: scores), "X17", ["passage"])


def test_cross_encoder_api_and_pair_cap_without_model_weights(monkeypatch) -> None:
    captured = {}

    class CrossEncoder:
        config = SimpleNamespace(max_position_embeddings=PAIR_LIMIT, num_labels=1)
        max_length = PAIR_LIMIT

        def __init__(self, model_id, **kwargs):
            captured["load"] = kwargs

        def tokenizer(self, question, passage, **flags):
            assert flags["add_special_tokens"] and not flags["truncation"]
            return {"input_ids": list(range(len(question) + len(passage)))}

        def predict(self, pairs, **kwargs):
            captured["predict"] = kwargs
            return SimpleNamespace(tolist=lambda: [0.4] * len(pairs))

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=CrossEncoder))
    monkeypatch.setitem(sys.modules, "torch.nn", SimpleNamespace(Identity=object))
    adapter = CrossEncoderReranker()
    assert not captured
    with pytest.raises(RerankFailure, match="512"):
        rerank_scores(adapter, "test", ["x" * PAIR_LIMIT])
    assert "predict" not in captured
    assert captured["load"]["model_kwargs"]["use_safetensors"]
    assert captured["load"]["revision"] == RERANK_REVISION
    assert not captured["load"]["trust_remote_code"]
    assert rerank_scores(adapter, "test", ["short"]) == [0.4]
    assert captured["predict"]["batch_size"] == RERANK_BATCH and not captured["predict"]["apply_softmax"]
    with pytest.raises(RerankFailure, match="at most 20"):
        rerank_scores(adapter, "test", ["short"] * 21)


def copy_dev(root: Path) -> None:
    path = root / "data/evaluation/questions.jsonl"
    path.parent.mkdir()
    questions = (ROOT / "data/evaluation/questions.jsonl").read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line for line in questions if json.loads(line)["split"] == "dev") + "\n", encoding="utf-8")


def test_comparison_saves_dev_only_and_preserves_baseline(corpus, indexed) -> None:
    encoder, _, index = indexed
    copy_dev(corpus)
    dense = evaluate_dev(corpus, index, encoder)
    baseline = corpus / "artifacts/index/dev_report.json"
    original = baseline.read_bytes()
    with pytest.raises(ValueError, match="dev questions differ"):
        compare_dev(corpus, index, encoder, FakeReranker(), expected_dev_sha256="stale")
    result = compare_dev(corpus, index, encoder, FakeReranker(), expected_dev_sha256=dense["dev_sha256"])
    assert result["status"] == "ok" and baseline.read_bytes() == original
    assert result["config_sha256"] == digest(json_bytes(result["config"]))
    assert (corpus / result["freeze_path"]).is_file()
    for report in result["modes"].values():
        assert report["answerable_denominator"] == 9 and not report["model_filter_failures"]
        assert report["paraphrase_examples"]
        rows = [json.loads(line) for line in (corpus / report["retrieval_path"]).read_bytes().splitlines()]
        assert [row["question_id"] for row in rows] == [f"Q-{i:02}" for i in range(1, 13)]
        assert all(len(row["hits"]) <= 5 for row in rows)


def test_report_records_reranker_failure_without_freezing_or_falling_back(corpus, indexed) -> None:
    encoder, _, index = indexed
    copy_dev(corpus)

    def fail(*_):
        raise RuntimeError("fixture unavailable")

    result = compare_dev(corpus, index, encoder, SimpleNamespace(score=fail))
    assert result["status"] == "failed" and result["freeze_path"] is None
    report = result["modes"]["hybrid_rerank"]
    assert report["hit_at_5"] is None and report["recall_at_5"] is None
    rows = (corpus / report["retrieval_path"]).read_bytes().splitlines()
    row, = [json.loads(line) for line in rows]
    assert row["status"] == "rerank_failure" and not row["hits"]
    assert result["modes"]["hybrid"]["status"] == "ok"


def test_model_filter_violation_is_reported_without_metrics(corpus, indexed, monkeypatch) -> None:
    encoder, _, index = indexed
    copy_dev(corpus)
    original = index.collection.get
    monkeypatch.setattr(index.collection, "get", lambda include, **kwargs: original(include=include))
    report = evaluate_dev(corpus, index, encoder, mode="hybrid")
    assert report["status"] == "failed" and report["hit_at_5"] is None
    assert report["model_filter_failures"] == [f"Q-{i:02}" for i in range(1, 13)]


def test_compare_checks_hosted_baseline_before_model_loading(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.setattr("repair_assistant.cli.MiniLMEncoder", lambda *_: pytest.fail("baseline required"))
    assert main(["compare-retrieval", "--hosted", "--root", str(tmp_path)]) == 1
    assert "Phase 3 retrieval baseline" in json.loads(capsys.readouterr().err)["error"]


@pytest.mark.hosted
@pytest.mark.skipif(os.getenv("REPAIR_RUN_HOSTED") != "1", reason="requires eligible hosted runtime")
def test_hosted_real_embeddings_and_chroma(corpus) -> None:
    encoder = MiniLMEncoder()
    build_corpus(corpus, encoder.tokenizer)
    first = build_index(corpus, encoder)
    index = open_index(corpus, encoder)
    assert index.manifest == first and build_index(corpus, encoder) == first
    for question, model in (
        ("Which paper size should I use for Legal sheets?", "Lark 220"),
        ("Why does the preview look like Letter after I loaded longer paper?", "Lark 220"),
        ("Which paper size should I use for Legal sheets?", "Wren 630"),
        ("How many millimeters deep is the printer with its trays closed?", None),
    ):
        result = search(index, encoder, question, model)
        assert result.status == "ok" and len(result.hits) == 5
        assert all(hit.chunk.evidence_key == hit.chunk.locator() for hit in result.hits)
        if model:
            assert all(result.model_id in hit.chunk.model_ids for hit in result.hits)


@pytest.mark.hosted
@pytest.mark.skipif(os.getenv("REPAIR_RUN_RERANK") != "1", reason="requires eligible hosted cross-encoder runtime")
def test_hosted_cross_encoder_smoke(corpus) -> None:
    encoder = MiniLMEncoder()
    build_corpus(corpus, encoder.tokenizer)
    build_index(corpus, encoder)
    index = open_index(corpus, encoder)
    result = search(
        index, encoder, "Why does the preview look like Letter after I loaded longer paper?", "Lark 220",
        mode="hybrid_rerank", reranker=CrossEncoderReranker(),
    )
    assert len(result.hits) == 5
    assert len(result.ranking.reranker) <= 20
    assert all("FIC-LARK-220" in hit.chunk.model_ids for hit in result.hits)
