"""Run the frozen hosted benchmark and score its saved records offline."""

import csv
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from html import unescape
from io import StringIO
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Literal
from uuid import uuid4

from pydantic import Field

from repair_assistant.comparison import comparison_config
from repair_assistant.config import (
    FINAL_K,
    RETRIEVAL_MODES,
    RetrievalMode,
    load_config,
    within_root,
)
from repair_assistant.dataset import read_jsonl, require, sha256, validate_dataset
from repair_assistant.embeddings import MiniLMEncoder
from repair_assistant.generation import PROMPT_SHA256, QWEN_ID, QWEN_REVISION, QwenGenerator
from repair_assistant.ingest import atomic_write, digest, json_bytes, load_sources
from repair_assistant.pipeline import OPERATION_ERRORS, Answer, answer_question, require_baseline
from repair_assistant.rerank import CrossEncoderReranker
from repair_assistant.retrieval import RankingTrace, SearchResult, search
from repair_assistant.schemas import Contract, EvidenceKey, Question
from repair_assistant.vector_store import IndexManifest, open_index

QUESTION_SHA256 = "12685dc2af448313fdaffa9fe69038bba60f089377a5ce777d086589deee256c"
RETRIEVAL_REPEATS = 3
RUNS = "artifacts/benchmark_runs"
REVIEW_FIELDS = (
    "claim_id",
    "question_id",
    "mode",
    "claim",
    "cited_ids",
    "evidence",
    "verdict",
    "note",
)
QUALITY_TARGETS = {"hit_at_5": 0.80, "citation_support": 0.90, "unanswerable_abstention": 0.80}
CATEGORY_COUNTS = (
    "cases",
    "answered",
    "false_answers",
    "missed_gold",
    "partial_gold",
    "false_abstentions",
    "model_filter_errors",
    "context_issues",
    "invalid_generation",
    "retrieval_error_cases",
    "answer_errors",
    "runtime_errors",
    "answers_with_unsupported_claims",
)


class RetrievalHit(EvidenceKey):
    chunk_id: str


class RetrievalTrial(Contract):
    status: Literal["ok", "no_results", "unknown_model", "ambiguous_model", "error"]
    duration_ms: float = Field(ge=0, allow_inf_nan=False)
    hits: list[RetrievalHit] = Field(default_factory=list, max_length=FINAL_K)
    ranking: RankingTrace | None = None
    error_class: str | None = None


class CaseRun(Contract):
    question_id: str
    retrieval: list[RetrievalTrial] = Field(
        min_length=RETRIEVAL_REPEATS, max_length=RETRIEVAL_REPEATS
    )
    answer: Answer


class ClaimReview(Contract):
    claim_id: str
    verdict: Literal["pending", "supported", "unsupported", "unclear"] = "pending"
    note: str = ""


def frozen_questions(root: Path) -> list[Question]:
    validate_dataset(root)
    path = within_root(root, load_config(root).questions)
    require(
        sha256(path) == QUESTION_SHA256, "question file differs from the approved Phase 1 freeze"
    )
    questions = read_jsonl(path, Question)
    holdout = [case for case in questions if case.split == "test"]
    require(
        len(holdout) == 36 and sum(case.expected_answerable for case in holdout) == 27,
        "expected 36 held-out cases with 27 answerable",
    )
    return questions


def verify_dev_freeze(
    root: Path,
    baseline: IndexManifest,
    dev: list[Question],
    device: str,
) -> tuple[dict, bytes, str]:
    dev_hash = digest(json_bytes([case.model_dump() for case in dev]))
    ids = {case.question_id for case in dev}
    expected = comparison_config(baseline, dev_hash, device, CrossEncoderReranker.__name__)
    freeze_hash = digest(json_bytes(expected))
    try:
        comparison = json.loads(within_root(root, "artifacts/dev_comparison.json").read_bytes())
        freeze_path = within_root(root, comparison["freeze_path"])
        freeze = json.loads(freeze_path.read_bytes())
        lock = (freeze_path.parent / "requirements-ml.lock").read_bytes()
        smoke_bytes = (freeze_path.parent / "retrieval_smoke.json").read_bytes()
        smoke = json.loads(smoke_bytes)
        require(
            comparison["split"] == "dev"
            and comparison["status"] == "ok"
            and set(comparison["modes"]) == set(RETRIEVAL_MODES)
            and freeze["config_sha256"] == comparison["config_sha256"] == freeze_hash
            and digest(json_bytes(freeze["config"]))
            == digest(json_bytes(comparison["config"]))
            == freeze_hash,
            "measured dev freeze differs from the index, dev inputs, device or fixed settings",
        )
        baseline_report = json.loads(
            within_root(root, "artifacts/index/dev_report.json").read_bytes()
        )
        require(
            baseline_report["dev_sha256"] == dev_hash, "Phase 3 baseline uses different dev inputs"
        )
        require(
            smoke["status"] == "ok"
            and smoke["index_fingerprint"] == baseline.fingerprint
            and smoke["mode"] == "hybrid_rerank"
            and smoke["device"] == device
            and bool(smoke["hits"])
            and any(smoke["ranking"]["reranker"]),
            "Phase 5 retrieval smoke differs from the measured dev comparison",
        )
        for mode, report in comparison["modes"].items():
            payload = within_root(root, report["retrieval_path"]).read_bytes()
            rows = [json.loads(line) for line in payload.splitlines()]
            require(
                report["status"] == "ok"
                and report["mode"] == mode
                and report["dev_sha256"] == dev_hash
                and report["index_fingerprint"] == baseline.fingerprint
                and report["retrieval_sha256"] == digest(payload)
                and len(rows) == len(ids)
                and {row["question_id"] for row in rows} == ids
                and all(
                    row["index_fingerprint"] == baseline.fingerprint
                    and row.get("mode", row.get("retrieval_mode")) == mode
                    and row["status"] in {"ok", "no_results", "unknown_model", "ambiguous_model"}
                    for row in rows
                ),
                f"missing, changed or unsuccessful dev trace for {mode}",
            )
        require(bool(lock.strip()), "hosted environment lock is empty")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Complete or restore the verified Phase 5 dev freeze first. {exc}"
        ) from exc
    return freeze, lock, digest(smoke_bytes)


def verify_answer_smoke(root: Path, baseline: IndexManifest, device: str) -> dict[str, str]:
    directory = within_root(root, "artifacts/answers")
    try:
        names = (
            "hosted_smoke.jsonl",
            "hosted_smoke_summary.json",
            "citation_review.md",
            "answer_runs.jsonl",
        )
        smoke, summary, review, traces = [(directory / name).read_bytes() for name in names]
        rows = [json.loads(line) for line in smoke.splitlines()]
        records = [json.loads(line) for line in traces.splitlines()]
        require(
            bool(review.strip())
            and len(rows) == json.loads(summary)["cases"] > 0
            and any(row["status"] == "answered" and row["claims"] for row in rows)
            and all(
                row["exit_code"] == 0
                and row["status"] != "error"
                and row["trace"]["index_fingerprint"] == baseline.fingerprint
                and row["trace"]["prompt_sha256"] == PROMPT_SHA256
                and row["trace"]["device"] == device
                and row["trace"]["model_id"] == QWEN_ID
                and row["trace"]["revision"] == QWEN_REVISION
                and any(record["run_id"] == row["trace"]["run_id"] for record in records)
                for row in rows
            ),
            "hosted smoke or reviewed traces are missing or incompatible",
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Complete the hosted Phase 4 cited-answer smoke and review first. {exc}"
        ) from exc
    return {
        name: digest(payload)
        for name, payload in zip(names, (smoke, summary, review, traces), strict=True)
    }


def run_benchmark(root: Path, device: str, *, reviewed: bool) -> dict:
    baseline = require_baseline(root)
    require(reviewed, "confirm the pre-freeze dev and citation reviews with --confirm-reviewed")
    questions = frozen_questions(root)
    dev = [case for case in questions if case.split == "dev"]
    holdout = [case for case in questions if case.split == "test"]
    freeze, lock, retrieval_smoke_hash = verify_dev_freeze(root, baseline, dev, device)
    smoke_hashes = verify_answer_smoke(root, baseline, device)
    try:
        installed = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze", "--exclude-editable"]
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError("could not verify the hosted environment lock") from exc
    require(
        installed.splitlines() == lock.splitlines(),
        "installed hosted packages differ from the tested lock",
    )

    from chromadb.errors import ChromaError

    encoder = MiniLMEncoder(device)
    index = open_index(root, encoder)
    require(index.manifest == baseline, "opened index differs from the measured baseline")
    sources = {
        source.source_id: source
        for source in load_sources(root, load_config(root))
        if source.status == "approved"
    }
    generator = QwenGenerator(device)
    reranker = CrossEncoderReranker(device)
    errors = (*OPERATION_ERRORS, ChromaError)

    def retrieve(question: str, model: str | None, mode: RetrievalMode) -> SearchResult:
        return search(
            index,
            encoder,
            question,
            model,
            mode=mode,
            reranker=reranker if mode == "hybrid_rerank" else None,
        )

    def answer(case: Question, mode: RetrievalMode) -> Answer:
        def guarded_retrieve(question: str, model: str | None) -> SearchResult:
            try:
                return retrieve(question, model, mode)
            except ChromaError as exc:
                raise RuntimeError("hosted retrieval failed") from exc

        return answer_question(
            case.question,
            case.model_id,
            retrieve=guarded_retrieve,
            generator=generator,
            models=index.models,
            sources=sources,
            code_models=index.code_models,
            retrieval_mode=mode,
            corpus_fingerprint=baseline.config.corpus_fingerprint,
            index_fingerprint=baseline.fingerprint,
        )

    warmup = next(case for case in dev if case.expected_answerable)
    for mode in RETRIEVAL_MODES:
        warm = retrieve(warmup.question, warmup.model_id, mode)
        require(warm.status == "ok" and bool(warm.hits), f"dev retrieval warm-up failed for {mode}")
    warmed = answer(warmup, "dense")
    require(
        warmed.trace.output_tokens is not None
        and (warmed.status != "error" or warmed.trace.prevalidation_invalid is True),
        f"generator warm-up failed: {warmed.reason_code}",
    )

    run_id = uuid4().hex
    directory = within_root(root, f"{RUNS}/{run_id}")
    directory.mkdir(parents=True, exist_ok=False)
    output_hashes: dict[str, str] = {}

    for mode in RETRIEVAL_MODES:
        rows = []
        for case in holdout:
            trials = []
            for _ in range(RETRIEVAL_REPEATS):
                started = perf_counter()
                try:
                    result = retrieve(case.question, case.model_id, mode)
                    trials.append(
                        RetrievalTrial(
                            status=result.status,
                            duration_ms=result.duration_ms,
                            ranking=result.ranking,
                            hits=[
                                RetrievalHit(
                                    source_id=h.chunk.source_id,
                                    physical_page=h.chunk.physical_page,
                                    ticket_id=h.chunk.ticket_id,
                                    chunk_id=h.chunk.chunk_id,
                                )
                                for h in result.hits
                            ],
                        )
                    )
                except errors as exc:
                    trials.append(
                        RetrievalTrial(
                            status="error",
                            error_class=type(exc).__name__,
                            duration_ms=(perf_counter() - started) * 1000,
                        )
                    )
            row = CaseRun(question_id=case.question_id, retrieval=trials, answer=answer(case, mode))
            rows.append(row)
        payload = b"".join(json_bytes(row.model_dump()) for row in rows)
        atomic_write(directory / f"{mode}.jsonl", payload)
        output_hashes[mode] = digest(payload)

    atomic_write(directory / "requirements-ml.lock", lock)
    atomic_write(
        directory / "run.json",
        json_bytes(
            {
                "run_id": run_id,
                "created_utc": datetime.now(UTC).isoformat(),
                "split": "test",
                "benchmark": "synthetic-only",
                "questions_sha256": QUESTION_SHA256,
                "freeze": freeze,
                "requirements_sha256": digest(lock),
                "hosted_smoke_sha256": smoke_hashes,
                "rows_sha256": output_hashes,
                "retrieval_smoke_sha256": retrieval_smoke_hash,
                "warmup_dev_id": warmup.question_id,
                "retrieval_repeats": RETRIEVAL_REPEATS,
                "generation": {
                    "device": generator.device,
                    "precision": generator.precision,
                    "implementation": generator.implementation,
                    "decoding": "greedy",
                },
            }
        ),
    )
    return score_benchmark(root, run_id)


def claim_ids(row: CaseRun) -> list[str]:
    return [f"{row.answer.trace.run_id}:{n}" for n in range(1, len(row.answer.claims) + 1)]


def read_claim_reviews(path: Path, by_mode: dict[str, list[CaseRun]]) -> tuple[dict[str, str], str]:
    expected = {}
    for mode, rows in by_mode.items():
        for row in rows:
            for key, claim in zip(claim_ids(row), row.answer.claims, strict=True):
                require(key not in expected, "duplicate displayed claim ID")
                claim_text = unescape(claim.text)
                # Quoting a CSV cell does not stop a spreadsheet evaluating a formula.
                if claim_text.lstrip().startswith(("=", "+", "-", "@")) or claim_text.startswith(
                    ("\t", "\r", "\n")
                ):
                    claim_text = "'" + claim_text
                expected[key] = {
                    "claim_id": key,
                    "question_id": row.question_id,
                    "mode": mode,
                    "claim": claim_text,
                    "cited_ids": ", ".join(c.evidence_id for c in claim.citations),
                    "evidence": json.dumps(
                        [
                            c.model_dump(
                                include={
                                    "evidence_id",
                                    "chunk_id",
                                    "source_id",
                                    "physical_page",
                                    "ticket_id",
                                    "synthetic",
                                }
                            )
                            for c in claim.citations
                        ],
                        ensure_ascii=False,
                    ),
                }

    payload = path.read_bytes() if path.exists() else None
    if payload is None:
        require(
            not (path.parent / "metrics.json").exists(), "restore the saved claim review worksheet"
        )
        legacy = path.with_name("review.jsonl")
        entries = (
            read_jsonl(legacy, ClaimReview)
            if legacy.exists()
            else [ClaimReview(claim_id=key) for key in expected]
        )
    else:
        entries = []
        try:
            with StringIO(payload.decode("utf-8-sig"), newline="") as file:
                reader = csv.DictReader(file, strict=True)
                require(
                    reader.fieldnames is not None
                    and sorted(reader.fieldnames) == sorted(REVIEW_FIELDS),
                    "invalid claim review CSV header",
                )
                for record in reader:
                    key = record["claim_id"]
                    require(
                        None not in record
                        and None not in record.values()
                        and key in expected
                        and all(record[field] == value for field, value in expected[key].items()),
                        "claim review CSV identifiers or claim details differ from the saved run",
                    )
                    entries.append(
                        ClaimReview(
                            claim_id=key,
                            verdict=record["verdict"].strip() or "pending",
                            note=record["note"],
                        )
                    )
        except (csv.Error, UnicodeError) as exc:
            raise ValueError("invalid claim review CSV") from exc

    reviews = {entry.claim_id: entry.verdict for entry in entries}
    require(
        len(entries) == len(reviews) and reviews.keys() == expected.keys(),
        "citation reviews must match every displayed claim exactly once",
    )
    require(
        all(entry.verdict == "pending" or bool(entry.note.strip()) for entry in entries),
        "record a review note for each completed verdict",
    )
    if payload is None:
        output = StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(expected[entry.claim_id] | entry.model_dump() for entry in entries)
        payload = output.getvalue().encode("utf-8-sig")
        atomic_write(path, payload)
    return reviews, digest(payload)


def rate(numerator: int | float, denominator: int) -> dict:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def latency(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "n": len(values),
        "median_ms": median(values) if values else None,
        "p95_ms": ordered[math.ceil(0.95 * len(values)) - 1] if len(values) >= 20 else None,
    }


def require_coverage(holdout: dict[str, Question], rows: list[CaseRun]) -> None:
    require(
        len(rows) == len(holdout) and {row.question_id for row in rows} == set(holdout),
        "mode must contain exactly one row per held-out case",
    )


def score_mode(holdout: dict[str, Question], rows: list[CaseRun], reviews: dict[str, str]) -> dict:
    require_coverage(holdout, rows)
    hits = []
    recall = []
    misses = []
    retrieval_failures = []
    answer_errors = []
    answerable_abstained = unanswerable_correct = 0
    before_valid = before_total = before_unmeasurable = after_valid = after_total = 0
    verdicts: Counter[str] = Counter()
    categories: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        case = holdout[row.question_id]
        trial = row.retrieval[0]
        result = row.answer
        counts = categories[case.category]
        counts["cases"] += 1
        counts["answered"] += result.status == "answered"
        counts["false_answers"] += result.status == "answered" and not case.expected_answerable
        counts["false_abstentions"] += (
            result.status == "insufficient_evidence" and case.expected_answerable
        )
        counts["context_issues"] += result.reason_code in {
            "no_context",
            "context_budget",
            "input_token_limit",
            "prompt_failure",
        }
        counts["invalid_generation"] += result.trace.prevalidation_invalid is True
        counts["model_filter_errors"] += result.trace.error_class == "ModelFilterError" or any(
            trial.error_class == "ModelFilterError" for trial in row.retrieval
        )
        counts["retrieval_error_cases"] += any(trial.status == "error" for trial in row.retrieval)
        if case.expected_answerable:
            gold = {key.identity() for key in case.gold_evidence_keys}
            retrieved = {hit.identity() for hit in trial.hits} if trial.status == "ok" else set()
            found = gold & retrieved
            hits.append(bool(found))
            recall.append(len(found) / len(gold))
            if not found:
                misses.append(row.question_id)
                counts["missed_gold"] += 1
            elif found != gold:
                counts["partial_gold"] += 1
            answerable_abstained += result.status == "insufficient_evidence"
        elif result.status == "insufficient_evidence":
            unanswerable_correct += case.category != "ambiguous_model" or bool(
                result.clarifying_question
            )

        for repeat, trial in enumerate(row.retrieval, 1):
            if trial.status == "error":
                retrieval_failures.append(
                    {
                        "question_id": row.question_id,
                        "repeat": repeat,
                        "error_class": trial.error_class,
                    }
                )
        if result.status == "error":
            counts["answer_errors"] += 1
            counts["runtime_errors"] += result.reason_code.endswith("_failure")
            answer_errors.append(
                {
                    "question_id": row.question_id,
                    "reason": result.reason_code,
                    "error_class": result.trace.error_class,
                }
            )
        draft = result.trace.draft_citation_counts
        if draft:
            require(0 <= draft["valid"] <= draft["total"], "invalid draft citation counts")
            before_total += draft["total"]
            before_valid += draft["valid"]
        else:
            before_unmeasurable += result.trace.output_tokens is not None
        claim_verdicts = [reviews[key] for key in claim_ids(row)]
        verdicts.update(claim_verdicts)
        counts["answers_with_unsupported_claims"] += "unsupported" in claim_verdicts
        for claim in result.claims:
            for citation in claim.citations:
                after_total += 1
                after_valid += (
                    result.trace.context_citations.get(citation.evidence_id) == citation.chunk_id
                )

    reviewed = verdicts["supported"] + verdicts["unsupported"] + verdicts["unclear"]
    support = rate(verdicts["supported"], sum(verdicts.values()))
    if verdicts["pending"]:
        support["rate"] = None
    report = {
        "cases": len(rows),
        "answered_count": sum(counts["answered"] for counts in categories.values()),
        "false_answer_count": sum(counts["false_answers"] for counts in categories.values()),
        "answer_error_count": len(answer_errors),
        "by_category": {
            category: {metric: counts[metric] for metric in CATEGORY_COUNTS}
            for category, counts in sorted(categories.items())
        },
        "hit_at_5": rate(sum(hits), len(hits)),
        "recall_at_5": rate(math.fsum(recall), len(recall)),
        "retrieval_misses": misses,
        "unanswerable_abstention": rate(unanswerable_correct, len(rows) - len(hits)),
        "answerable_abstention": rate(answerable_abstained, len(hits)),
        "answer_errors": answer_errors,
        "error_rate": rate(len(answer_errors), len(rows)),
        "retrieval_failures": retrieval_failures,
        "answer_outcomes": [
            {
                "question_id": row.question_id,
                "status": row.answer.status,
                "reason": row.answer.reason_code,
            }
            for row in rows
        ],
        "citation_validity_before": rate(before_valid, before_total),
        "generated_replies_without_citation_counts": before_unmeasurable,
        "citation_validity_after": rate(after_valid, after_total),
        "invalid_displayed_ids": after_total - after_valid,
        "citation_support": support
        | {
            "reviewed": reviewed,
            **{name: verdicts[name] for name in ("supported", "unsupported", "unclear", "pending")},
        },
        "retrieval_latency": latency(
            [trial.duration_ms for row in rows for trial in row.retrieval]
        ),
        "end_to_end_latency": latency([row.answer.trace.durations_ms["total"] for row in rows]),
    }
    report["quality_targets"] = {
        metric: {
            "target": target,
            "met": report[metric]["rate"] >= target if report[metric]["rate"] is not None else None,
        }
        for metric, target in QUALITY_TARGETS.items()
    }
    return report


def render_comparison(report: dict) -> bytes:
    def metric_cell(metric: dict) -> str:
        fraction = f"{metric['numerator']:.4g}/{metric['denominator']}"
        percentage = "N/A" if metric["rate"] is None else f"{metric['rate']:.1%}"
        return f"{percentage} ({fraction})"

    def timing_cell(timing: dict) -> str:
        median_ms, p95_ms = (timing[key] for key in ("median_ms", "p95_ms"))
        median_label = "N/A" if median_ms is None else f"{median_ms:.2f}"
        p95_label = "N/A" if p95_ms is None else f"{p95_ms:.2f}"
        return f"{median_label} / {p95_label} (n={timing['n']})"

    lines = [
        "# Held-out benchmark comparison",
        "",
        f"Synthetic-only run `{report['run_id']}`. Run status `{report['status']}`. "
        f"Citation review `{report['review_status']}`.",
        "",
        "| Mode | Cases | Hit@5 | Recall@5 | Citation validity (before / after) | Citation support |"
        " Unanswerable abstention | Answerable abstention | Errors | Answered | False answers |",
        "| --- " + "| ---: " * 10 + "|",
    ]
    for mode, result in report["modes"].items():
        metrics = [metric_cell(result[key]) for key in ("hit_at_5", "recall_at_5")]
        validity = " / ".join(
            metric_cell(result[f"citation_validity_{stage}"]) for stage in ("before", "after")
        )
        metrics.extend(
            [
                validity,
                *(
                    metric_cell(result[key])
                    for key in (
                        "citation_support",
                        "unanswerable_abstention",
                        "answerable_abstention",
                        "error_rate",
                    )
                ),
            ]
        )
        cells = [
            mode,
            str(result["cases"]),
            *metrics,
            str(result["answered_count"]),
            str(result["false_answer_count"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Recall@5 uses the sum of per-case gold fractions over the answerable case count. "
            "False answers are displayed answers on unanswerable cases.",
            "",
            "## Quality targets",
            "",
            "| Mode | Hit@5 ≥80% | Citation support ≥90% | Unanswerable abstention ≥80% | Invalid displayed IDs (target 0) |",
            "| --- | --- | --- | --- | ---: |",
        ]
    )
    for mode, result in report["modes"].items():
        flags = [result["quality_targets"][metric]["met"] for metric in QUALITY_TARGETS]
        checks = ["N/A" if flag is None else "Met" if flag else "Below target" for flag in flags]
        lines.append(
            "| " + " | ".join([mode, *checks, str(result["invalid_displayed_ids"])]) + " |"
        )
    generation = report["generation"]
    lines.extend(
        [
            "",
            "## Warm latency",
            "",
            f"Device `{generation['device']}`. Generator precision `{generation['precision']}`. "
            "Median / p95 in milliseconds. First-use load and warm-up are excluded. "
            "The p95 requires at least 20 observations. Hosted timing is descriptive.",
            "",
            "| Mode | Retrieval (three trials per case) | End-to-end (one attempt per case) |",
            "| --- | ---: | ---: |",
        ]
    )
    for mode, result in report["modes"].items():
        lines.append(
            f"| {mode} | {timing_cell(result['retrieval_latency'])} | "
            f"{timing_cell(result['end_to_end_latency'])} |"
        )
    lines.extend(
        [
            "",
            "## Failures by question category",
            "",
            "| Mode | Category | Cases | Gold missed | Gold partial | Model filter errors | Context issues |"
            " Invalid generation | False abstentions | False answers | Retrieval error cases | Runtime errors |"
            " Answers with unsupported claims |",
            "| --- | --- " + "| ---: " * 11 + "|",
        ]
    )
    for mode, result in report["modes"].items():
        for category, counts in result["by_category"].items():
            values = [
                counts[key]
                for key in (
                    "cases",
                    "missed_gold",
                    "partial_gold",
                    "model_filter_errors",
                    "context_issues",
                    "invalid_generation",
                    "false_abstentions",
                    "false_answers",
                    "retrieval_error_cases",
                    "runtime_errors",
                    "answers_with_unsupported_claims",
                )
            ]
            lines.append("| " + " | ".join([mode, category, *map(str, values)]) + " |")
    return ("\n".join(lines) + "\n").encode()


def score_benchmark(root: Path, run_id: str) -> dict:
    require(bool(re.fullmatch(r"[0-9a-f]{32}", run_id)), "invalid benchmark run ID")
    directory = within_root(root, f"{RUNS}/{run_id}")
    run = json.loads((directory / "run.json").read_bytes())
    require(
        run["run_id"] == run_id
        and run["questions_sha256"] == QUESTION_SHA256
        and run["split"] == "test"
        and run["benchmark"] == "synthetic-only",
        "run metadata differs from the frozen benchmark",
    )
    freeze = run["freeze"]["config"]
    generation = run["generation"]
    require(
        run["freeze"]["config_sha256"] == digest(json_bytes(freeze))
        and run["requirements_sha256"] == sha256(directory / "requirements-ml.lock"),
        "run freeze or dependency lock has changed",
    )
    require(
        generation["device"] == freeze["device"]
        and generation["device"] in {"cpu", "cuda"}
        and generation["precision"] in {"float32", "float16", "bfloat16"},
        "run generation device or precision differs from the benchmark settings",
    )
    holdout = {case.question_id: case for case in frozen_questions(root) if case.split == "test"}
    rows = {}
    for mode in RETRIEVAL_MODES:
        path = directory / f"{mode}.jsonl"
        require(sha256(path) == run["rows_sha256"][mode], f"changed benchmark rows for {mode}")
        rows[mode] = read_jsonl(path, CaseRun)
        require_coverage(holdout, rows[mode])
        for row in rows[mode]:
            trace = row.answer.trace
            require(
                trace.retrieval_mode == mode
                and trace.index_fingerprint == freeze["index_fingerprint"]
                and trace.corpus_fingerprint == freeze["dense"]["corpus_fingerprint"]
                and trace.device == freeze["device"]
                and trace.precision == generation["precision"]
                and trace.implementation == generation["implementation"]
                and trace.prompt_sha256 == freeze["answer"]["prompt_sha256"]
                and trace.model_id == freeze["answer"]["model"]
                and trace.revision == freeze["answer"]["revision"]
                and trace.input_cap == freeze["answer"]["input_cap"]
                and trace.output_cap == freeze["answer"]["output_cap"],
                f"answer trace differs from the run freeze for {mode}/{row.question_id}",
            )
    reviews, review_sha256 = read_claim_reviews(directory / "review_claims.csv", rows)
    reports = {mode: score_mode(holdout, rows[mode], reviews) for mode in RETRIEVAL_MODES}
    review_status = (
        "pending" if "pending" in reviews.values() else "complete" if reviews else "no_claims"
    )
    status = "pending_review" if review_status == "pending" else "ok"
    if any(
        report["invalid_displayed_ids"] or report["retrieval_failures"] or report["answer_errors"]
        for report in reports.values()
    ):
        status = "failed"
    merged = b"".join(
        json_bytes(row.model_dump() | {"mode": mode})
        for mode, records in rows.items()
        for row in records
    )
    report = {
        **run,
        "status": status,
        "review_status": review_status,
        "review_sha256": review_sha256,
        "test_runs_sha256": digest(merged),
        "modes": reports,
    }
    atomic_write(directory / "test_runs.jsonl", merged)
    atomic_write(directory / "comparison.md", render_comparison(report))
    payload = json_bytes(report)
    atomic_write(directory / "metrics.json", payload)
    atomic_write(directory / "report.json", payload)
    return report
