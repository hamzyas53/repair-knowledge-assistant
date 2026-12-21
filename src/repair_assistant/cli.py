"""Offline CLI; one JSON event on stdout or stderr."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from repair_assistant.comparison import compare_dev
from repair_assistant.config import FINAL_K, RETRIEVAL_MODES, load_config, within_root
from repair_assistant.dataset import validate_dataset
from repair_assistant.embeddings import MiniLMEncoder
from repair_assistant.evaluate import run_benchmark, score_benchmark
from repair_assistant.generation import QwenGenerator
from repair_assistant.ingest import build_corpus, inspect_evidence, load_sources
from repair_assistant.pipeline import (
    OPERATION_ERRORS,
    Answer,
    AnswerTrace,
    BaselinePending,
    answer_question,
    require_baseline,
    write_answer_log,
)
from repair_assistant.rerank import CrossEncoderReranker
from repair_assistant.retrieval import evaluate_dev, search
from repair_assistant.schemas import EvidenceKey
from repair_assistant.vector_store import build_index, open_index


def answer_command(args: argparse.Namespace) -> Answer:
    started = perf_counter()
    trace = AnswerTrace(device=args.device, retrieval_mode=args.mode)
    errors = OPERATION_ERRORS
    try:
        if not args.hosted:
            raise BaselinePending("Run answer with --hosted inside an eligible notebook.")
        manifest = require_baseline(args.root)
        trace.index_fingerprint = manifest.fingerprint
        trace.corpus_fingerprint = manifest.config.corpus_fingerprint
        try:
            from chromadb.errors import ChromaError
        except ImportError:
            pass
        else:
            errors = (*errors, ChromaError)
        encoder = MiniLMEncoder(args.device)
        index = open_index(args.root, encoder)
        if index.manifest.fingerprint != manifest.fingerprint:
            raise BaselinePending("The opened index differs from the verified retrieval baseline.")
        sources = {source.source_id: source for source in load_sources(args.root, load_config(args.root))}
        generator = QwenGenerator(args.device)
        reranker = CrossEncoderReranker(args.device) if args.mode == "hybrid_rerank" else None
    except BaselinePending as exc:
        trace.error_class = type(exc).__name__
        result = Answer(status="error", reason_code="hosted_baseline_pending", message=str(exc), trace=trace)
    except errors as exc:
        trace.error_class = type(exc).__name__
        result = Answer(
            status="error", reason_code="hosted_initialization_failure",
            message="The index or Qwen could not initialize in the hosted runtime.", trace=trace,
        )
    else:
        def retrieve(question: str, model: str | None):
            try:
                return search(index, encoder, question, model, mode=args.mode, reranker=reranker)
            except errors as exc:
                raise RuntimeError("hosted retrieval failed") from exc

        result = answer_question(
            args.question, args.model, retrieve=retrieve,
            generator=generator, models=index.models, sources=sources,
            corpus_fingerprint=manifest.config.corpus_fingerprint, index_fingerprint=manifest.fingerprint,
            code_models=index.code_models, retrieval_mode=args.mode,
        )
    result.trace.durations_ms["command_total"] = round((perf_counter() - started) * 1000, 3)
    write_answer_log(args.root, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Repair Knowledge Assistant")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate-data", help="Check corpus and frozen evaluation")
    build = commands.add_parser("build-corpus", help="Build a corpus with the offline token counter")
    inspect = commands.add_parser("inspect-evidence", help="Show one original evidence record")
    inspect.add_argument("source_id")
    selector = inspect.add_mutually_exclusive_group(required=True)
    selector.add_argument("--page", type=int)
    selector.add_argument("--ticket-id")
    index = commands.add_parser("build-index", help="Build a hosted MiniLM and Chroma index")
    index.add_argument("--rebuild", action="store_true")
    index.add_argument("--prepare-corpus", action="store_true", help="Rebuild chunks with the MiniLM tokenizer")
    query = commands.add_parser("search", help="Run one hosted retrieval query")
    query.add_argument("question")
    query.add_argument("--model")
    query.add_argument("--top-k", type=int, default=FINAL_K)
    evaluate = commands.add_parser("eval-retrieval", help="Score hosted retrieval on the frozen dev split")
    compare = commands.add_parser("compare-retrieval", help="Compare all three modes on the frozen dev split")
    benchmark = commands.add_parser("benchmark", help="Run the frozen held-out benchmark in the hosted notebook")
    benchmark.add_argument("--confirm-reviewed", action="store_true",
                           help="Confirm Phase 4 and 5 review without holdout-informed tuning")
    score = commands.add_parser("score-benchmark", help="Score saved Phase 6 artifacts and claim reviews offline")
    score.add_argument("benchmark_run_id")
    answer = commands.add_parser("answer", help="Answer from evidence in the verified hosted index")
    answer.add_argument("question")
    answer.add_argument("--model")
    for command in (query, evaluate, answer):
        command.add_argument("--mode", choices=RETRIEVAL_MODES, default="dense")
    for command in (index, query, evaluate, answer, compare, benchmark):
        command.add_argument("--hosted", action="store_true", help="Explicit opt-in from the hosted notebook")
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for command in (validate, build, inspect, index, query, evaluate, answer, compare, benchmark, score):
        command.add_argument("--root", type=Path, default=Path.cwd(), help="Repo root (default: cwd)")
    args = parser.parse_args(argv)
    started, run_id = perf_counter(), uuid4().hex
    try:
        if args.command == "validate-data":
            event = {"event": "data_validated", **validate_dataset(args.root)}
        elif args.command == "build-corpus":
            manifest = build_corpus(args.root)
            event = {"event": "corpus_built", **{
                key: manifest[key] for key in (
                    "chunks", "evidence_units", "chunks_sha256", "fingerprint", "settings",
                )
            }}
        elif args.command == "inspect-evidence":
            key = EvidenceKey(
                source_id=args.source_id, physical_page=args.page, ticket_id=args.ticket_id,
            )
            event = {"event": "evidence_inspected", **inspect_evidence(args.root, key)}
        elif args.command == "answer":
            result = answer_command(args)
            print(json.dumps({"event": "answer_finished", **result.model_dump()}, indent=2))
            return int(result.status == "error")
        elif args.command == "benchmark":
            if not args.hosted:
                raise ValueError("run benchmark with --hosted inside the eligible notebook")
            event = {"event": "benchmark_finished", **run_benchmark(
                args.root, args.device, reviewed=args.confirm_reviewed,
            )}
        elif args.command == "score-benchmark":
            event = {"event": "benchmark_scored", **score_benchmark(args.root, args.benchmark_run_id)}
        else:
            if not args.hosted:
                raise ValueError("run this command with --hosted inside the eligible notebook")
            baseline = require_baseline(args.root) if args.command == "compare-retrieval" else None
            encoder = MiniLMEncoder(args.device)
            if args.command == "build-index":
                if args.prepare_corpus:
                    build_corpus(args.root, encoder.tokenizer)
                manifest = build_index(args.root, encoder, rebuild=args.rebuild)
                event = {"event": "index_ready", **manifest.model_dump(), "device": encoder.device}
            else:
                dense_index = open_index(args.root, encoder)
                if baseline is not None:
                    if dense_index.manifest.fingerprint != baseline.fingerprint:
                        raise BaselinePending("The opened index differs from the verified retrieval baseline.")
                    dev_report = within_root(args.root, "artifacts/index/dev_report.json")
                    expected_dev_sha256 = json.loads(dev_report.read_bytes())["dev_sha256"]
                    report = compare_dev(args.root, dense_index, encoder, CrossEncoderReranker(args.device),
                                         expected_dev_sha256=expected_dev_sha256)
                    event = {"event": "dev_compared", **report}
                elif args.command == "search":
                    reranker = CrossEncoderReranker(args.device) if args.mode == "hybrid_rerank" else None
                    event = {
                        "event": "search_finished",
                        **search(dense_index, encoder, args.question, args.model, args.top_k,
                                 mode=args.mode, reranker=reranker).model_dump(),
                    }
                else:
                    reranker = CrossEncoderReranker(args.device) if args.mode == "hybrid_rerank" else None
                    event = {"event": "dev_evaluated", **evaluate_dev(
                        args.root, dense_index, encoder, mode=args.mode, reranker=reranker,
                    )}
            event.setdefault("run_id", run_id)
            event.setdefault("duration_ms", round((perf_counter() - started) * 1_000, 3))
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as exc:
        failure = "validation_failed" if args.command == "validate-data" else f"{args.command}_failed"
        print(json.dumps({"event": failure, "run_id": run_id, "error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(event, indent=2))
    return int(event.get("status") == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
