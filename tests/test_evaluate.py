import csv
import json
import sys
from types import SimpleNamespace

import pytest

from repair_assistant import evaluate
from repair_assistant.cli import main
from repair_assistant.config import RETRIEVAL_MODES, Config
from repair_assistant.generation import InvalidReply, parse_reply
from repair_assistant.ingest import digest, json_bytes
from repair_assistant.pipeline import Answer, AnswerTrace, DisplayClaim
from repair_assistant.render import Citation
from repair_assistant.retrieval import SearchResult
from repair_assistant.schemas import EvidenceKey, Question
from repair_assistant.vector_store import IndexConfig, IndexManifest

GOLD = [
    EvidenceKey(source_id="guide", physical_page=1),
    EvidenceKey(source_id="tickets", ticket_id="TEST-TICKET"),
]


def case(question_id, *, category="multi_source", split="test"):
    answerable = category not in {"ambiguous_model", "missing_evidence", "out_of_scope"}
    return Question(
        question_id=question_id,
        question=f"Fixture {question_id}",
        model_id="TEST" if answerable else None,
        category=category,
        split=split,
        expected_answerable=answerable,
        gold_evidence_keys=GOLD if answerable else [],
        expected_facts=["A fact"] if answerable else [],
        reason="Benchmark test fixture",
        issue_group=question_id,
    )


def result(status="insufficient_evidence", **fields):
    return Answer(
        status=status,
        reason_code="fixture",
        trace=AnswerTrace(device="cpu", durations_ms={"total": 4}),
        **fields,
    )


def displayed(text="A fact"):
    citation = Citation(
        evidence_id="CITE-1",
        evidence_key="guide#page=1",
        chunk_id="chunk-1",
        source_id="guide",
        title="Example",
        revision="1",
        synthetic=True,
        physical_page=1,
    )
    answer = result("answered", claims=[DisplayClaim(text=text, citations=[citation])])
    answer.trace.context_citations["CITE-1"] = "chunk-1"
    return answer


def test_metrics_keep_denominators_separate_and_review_all_claims():
    cases = [
        case("a"),
        case("b", category="ambiguous_model"),
        case("c", category="missing_evidence"),
    ]
    hit = evaluate.RetrievalHit(source_id="guide", physical_page=1, chunk_id="chunk-1")
    duplicate = hit.model_copy(update={"chunk_id": "chunk-2"})
    retrieval = evaluate.RetrievalTrial(status="ok", hits=[hit, duplicate], duration_ms=1)
    failed = evaluate.RetrievalTrial(status="error", error_class="RuntimeError", duration_ms=2)
    answered = displayed()
    answered.trace.draft_citation_counts = {"total": 2, "valid": 1}
    rows = [
        evaluate.CaseRun(
            question_id="a", retrieval=[retrieval, failed, retrieval], answer=answered
        ),
        evaluate.CaseRun(
            question_id="b", retrieval=[retrieval] * 3, answer=result(clarifying_question="Model?")
        ),
        evaluate.CaseRun(question_id="c", retrieval=[retrieval] * 3, answer=result("error")),
    ]
    labels = {question.question_id: question for question in cases}
    (key,) = evaluate.claim_ids(rows[0])
    report = evaluate.score_mode(labels, rows, {key: "unclear"})
    assert report["hit_at_5"] == evaluate.rate(1, 1)
    assert report["recall_at_5"] == evaluate.rate(0.5, 1)
    assert report["by_category"]["multi_source"]["partial_gold"] == 1
    assert report["unanswerable_abstention"] == evaluate.rate(1, 2)
    assert report["error_rate"] == evaluate.rate(1, 3)
    assert report["retrieval_failures"] == [
        {"question_id": "a", "repeat": 2, "error_class": "RuntimeError"}
    ]
    assert report["citation_validity_before"] == evaluate.rate(1, 2)
    assert report["citation_validity_after"] == evaluate.rate(1, 1)
    assert report["citation_support"]["rate"] == 0 and report["citation_support"]["unclear"] == 1
    assert report["retrieval_latency"] == {"n": 9, "median_ms": 1, "p95_ms": None}
    assert evaluate.latency(list(range(1, 21)))["p95_ms"] == 19
    with pytest.raises(ValueError, match="exactly one row"):
        evaluate.score_mode(labels, [*rows[:2], rows[1]], {key: "pending"})
    answered.trace.context_citations["CITE-1"] = "different-chunk"
    report = evaluate.score_mode(labels, rows, {key: "pending"})
    assert report["invalid_displayed_ids"] == 1
    assert report["citation_support"]["rate"] is None


def test_category_error_analysis_and_empty_denominators():
    choices = {
        "code": case("code", category="exact_code"),
        "negative": case("negative", category="missing_evidence"),
        "paraphrase": case("paraphrase", category="paraphrased_symptom"),
        "wrong-model": case("wrong-model", category="distractor_model"),
    }
    empty = evaluate.RetrievalTrial(status="no_results", duration_ms=1)
    failed = evaluate.RetrievalTrial(status="error", duration_ms=2, error_class="ModelFilterError")
    abstained = result().model_copy(update={"reason_code": "context_budget"})
    blocked = result("error")
    blocked.trace.prevalidation_invalid = True
    runtime = result("error").model_copy(update={"reason_code": "retrieval_failure"})
    unsupported = displayed()
    rows = [
        evaluate.CaseRun(question_id="code", retrieval=[empty] * 3, answer=abstained),
        evaluate.CaseRun(question_id="negative", retrieval=[empty] * 3, answer=unsupported),
        evaluate.CaseRun(question_id="paraphrase", retrieval=[empty] * 3, answer=blocked),
        evaluate.CaseRun(question_id="wrong-model", retrieval=[failed] * 3, answer=runtime),
    ]
    reviews = {evaluate.claim_ids(rows[1])[0]: "unsupported"}
    report = evaluate.score_mode(choices, rows, reviews)
    assert (
        report["answered_count"],
        report["false_answer_count"],
        report["answer_error_count"],
    ) == (1, 1, 2)
    assert report["hit_at_5"] == evaluate.rate(0, 3)
    assert report["answerable_abstention"] == evaluate.rate(1, 3)
    assert report["unanswerable_abstention"] == evaluate.rate(0, 1)
    categories = report["by_category"]
    assert (
        categories["exact_code"]["missed_gold"] == categories["exact_code"]["context_issues"] == 1
    )
    assert categories["exact_code"]["false_abstentions"] == 1
    assert categories["missing_evidence"]["answers_with_unsupported_claims"] == 1
    assert categories["paraphrased_symptom"]["invalid_generation"] == 1
    assert (
        categories["distractor_model"]["model_filter_errors"]
        == categories["distractor_model"]["runtime_errors"]
        == 1
    )
    assert categories["distractor_model"]["retrieval_error_cases"] == 1
    assert report["quality_targets"]["hit_at_5"] == {"target": 0.80, "met": False}
    empty_report = evaluate.score_mode({}, [], {})
    for metric in (
        "hit_at_5",
        "unanswerable_abstention",
        "citation_validity_after",
        "citation_support",
    ):
        assert empty_report[metric]["rate"] is None
    assert empty_report["quality_targets"]["citation_support"]["met"] is None


def test_review_worksheet_migrates_legacy_verdict_and_escapes_claim(tmp_path):
    trial = evaluate.RetrievalTrial(status="no_results", duration_ms=1)
    row = evaluate.CaseRun(
        question_id="a", retrieval=[trial] * 3, answer=displayed('=1+1, "example"')
    )
    (key,) = evaluate.claim_ids(row)
    legacy = tmp_path / "review.jsonl"
    legacy.write_bytes(json_bytes({"claim_id": key, "verdict": "unclear", "note": "Legacy note"}))
    path = tmp_path / "review_claims.csv"
    by_mode = {"dense": [row]}
    assert evaluate.read_claim_reviews(path, by_mode)[0] == {key: "unclear"}
    with path.open(encoding="utf-8-sig", newline="") as file:
        header, record = csv.reader(file)
    assert record[header.index("claim")] == '\'=1+1, "example"'
    assert record[header.index("note")] == "Legacy note"
    assert evaluate.read_claim_reviews(path, by_mode) == (
        {key: "unclear"},
        digest(path.read_bytes()),
    )
    with path.open("a", encoding="utf-8", newline="") as file:
        csv.writer(file).writerow(record)
    with pytest.raises(ValueError, match="exactly once"):
        evaluate.read_claim_reviews(path, by_mode)


def test_prevalidation_counts_unknown_ids_even_when_reply_is_withheld():
    counts = {}
    reply = json.dumps(
        {
            "status": "answered",
            "reason_code": "supported",
            "claims": [{"text": "A fact", "evidence_ids": ["CITE-1", "CITE-4"]}],
        }
    )
    with pytest.raises(InvalidReply, match="invalid_citation"):
        parse_reply(reply, {"CITE-1"}, citation_counts=counts)
    assert counts == {"total": 2, "valid": 1}


def test_benchmark_gates_before_model_loading(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "MiniLMEncoder", lambda *_: pytest.fail("model initialization"))
    assert main(["benchmark", "--root", str(tmp_path)]) == 1
    assert "--hosted" in json.loads(capsys.readouterr().err)["error"]
    assert main(["benchmark", "--root", str(tmp_path), "--hosted", "--confirm-reviewed"]) == 1
    assert "Phase 3 retrieval baseline" in json.loads(capsys.readouterr().err)["error"]


def test_run_and_offline_rescore_use_same_cases_in_every_mode(tmp_path, monkeypatch):
    lock = b"fixture==1\n"
    config = IndexConfig(
        corpus_fingerprint="corpus",
        chunks_sha256="chunks",
        model_id="encoder",
        model_revision="rev",
        tokenizer="tokenizer",
        implementation="test",
        dimension=1,
        max_tokens=2,
    )
    index = IndexManifest(
        collection="repair_dense_" + "0" * 32,
        config=config,
        fingerprint=config.fingerprint(),
        chunks=1,
        build_device="cpu",
    )
    questions = [
        case("warmup", split="dev"),
        case("test-1"),
        case("test-2", category="missing_evidence"),
    ]
    artifacts = tmp_path / "artifacts"
    (artifacts / "index").mkdir(parents=True)
    dev_dir = artifacts / "fixture-dev"
    dev_dir.mkdir()
    dev_hash = digest(json_bytes([questions[0].model_dump()]))
    frozen = evaluate.comparison_config(index, dev_hash, "cpu", "CrossEncoderReranker")
    freeze = {"config": frozen, "config_sha256": digest(json_bytes(frozen))}
    (dev_dir / "freeze.json").write_bytes(json_bytes(freeze))
    (dev_dir / "requirements-ml.lock").write_bytes(lock)
    (dev_dir / "retrieval_smoke.json").write_bytes(
        json_bytes(
            {
                "status": "ok",
                "index_fingerprint": index.fingerprint,
                "device": "cpu",
                "mode": "hybrid_rerank",
                "hits": ["hit"],
                "ranking": {"reranker": ["hit"]},
            }
        )
    )
    (artifacts / "index/dev_report.json").write_bytes(json_bytes({"dev_sha256": dev_hash}))
    modes = {}
    for mode in RETRIEVAL_MODES:
        trace = json_bytes(
            {
                "question_id": "warmup",
                "status": "ok",
                "mode": mode,
                "index_fingerprint": index.fingerprint,
            }
        )
        path = dev_dir / f"{mode}.jsonl"
        path.write_bytes(trace)
        modes[mode] = {
            "status": "ok",
            "mode": mode,
            "dev_sha256": dev_hash,
            "index_fingerprint": index.fingerprint,
            "retrieval_sha256": digest(trace),
            "retrieval_path": path.relative_to(tmp_path).as_posix(),
        }
    (artifacts / "dev_comparison.json").write_bytes(
        json_bytes(
            freeze
            | {
                "status": "ok",
                "split": "dev",
                "modes": modes,
                "freeze_path": "artifacts/fixture-dev/freeze.json",
            }
        )
    )
    with pytest.raises(ValueError, match="freeze differs"):
        evaluate.verify_dev_freeze(tmp_path, index, questions[:1], "cuda")

    monkeypatch.setattr(evaluate, "frozen_questions", lambda _: questions)
    monkeypatch.setattr(evaluate, "require_baseline", lambda _: index)
    monkeypatch.setattr(evaluate, "verify_answer_smoke", lambda *_: {})
    monkeypatch.setattr(evaluate.subprocess, "check_output", lambda *_: lock)
    monkeypatch.setattr(evaluate, "MiniLMEncoder", lambda _: object())
    monkeypatch.setattr(
        evaluate,
        "open_index",
        lambda *_: SimpleNamespace(manifest=index, models={}, code_models={}),
    )
    monkeypatch.setattr(evaluate, "load_sources", lambda *_: [])
    monkeypatch.setattr(
        evaluate, "load_config", lambda _: Config(sources="", questions="", fingerprints="")
    )
    monkeypatch.setattr(
        evaluate,
        "QwenGenerator",
        lambda _: SimpleNamespace(device="cpu", precision="float32", implementation="fake"),
    )
    monkeypatch.setitem(
        sys.modules,
        "chromadb.errors",
        SimpleNamespace(ChromaError=type("ChromaError", (Exception,), {})),
    )
    searches = []

    def search(*_, mode, reranker):
        searches.append(mode)
        assert (reranker is not None) == (mode == "hybrid_rerank")
        return SearchResult.model_construct(
            status="ok",
            duration_ms=1,
            ranking=None,
            hits=[
                SimpleNamespace(
                    chunk=SimpleNamespace(
                        source_id="guide", physical_page=1, ticket_id=None, chunk_id="chunk-1"
                    )
                ),
            ],
        )

    def answer(question, _, **kwargs):
        output = displayed() if question == "Fixture test-1" else result()
        output.trace.retrieval_mode = kwargs["retrieval_mode"]
        output.trace.index_fingerprint = kwargs["index_fingerprint"]
        output.trace.corpus_fingerprint = kwargs["corpus_fingerprint"]
        output.trace.output_tokens = 3
        output.trace.precision = "float32"
        output.trace.implementation = "fake"
        return output

    monkeypatch.setattr(evaluate, "search", search)
    monkeypatch.setattr(evaluate, "answer_question", answer)
    report = evaluate.run_benchmark(tmp_path, "cpu", reviewed=True)
    assert searches[:3] == list(RETRIEVAL_MODES)
    assert all(searches.count(mode) == 7 for mode in RETRIEVAL_MODES)
    assert report["status"] == "pending_review"
    assert all(
        summary["cases"] == 2 and summary["retrieval_latency"]["n"] == 6
        for summary in report["modes"].values()
    )
    directory = tmp_path / evaluate.RUNS / report["run_id"]
    raw = (directory / "test_runs.jsonl").read_bytes()
    assert digest(raw) == report["test_runs_sha256"]
    assert {(row["mode"], row["question_id"]) for row in map(json.loads, raw.splitlines())} == {
        (mode, case_id) for mode in RETRIEVAL_MODES for case_id in ("test-1", "test-2")
    }
    review = directory / "review_claims.csv"
    with review.open(encoding="utf-8-sig", newline="") as file:
        entries = list(csv.DictReader(file))
    assert len(entries) == 3
    assert all(row["claim"] == "A fact" and row["cited_ids"] == "CITE-1" for row in entries)
    with review.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=entries[0])
        writer.writeheader()
        writer.writerows(
            row | {"verdict": "supported", "note": "Private fixture note"} for row in entries
        )
    scored = evaluate.score_benchmark(tmp_path, report["run_id"])
    assert scored["review_status"] == "complete"
    assert all(summary["citation_support"]["rate"] == 1 for summary in scored["modes"].values())
    assert json.loads((directory / "metrics.json").read_bytes()) == scored
    comparison = (directory / "comparison.md").read_text(encoding="utf-8")
    assert (
        "100.0% (1/1)" in comparison
        and "Warm latency" in comparison
        and "multi_source" in comparison
    )
    assert "A fact" not in comparison and "Private fixture note" not in comparison
    path = directory / "dense.jsonl"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="changed benchmark rows"):
        evaluate.score_benchmark(tmp_path, report["run_id"])
