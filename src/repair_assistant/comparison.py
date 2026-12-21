"""Compare retrieval variants on dev and bind their settings to reproducible artifacts."""

from importlib.metadata import version
from pathlib import Path
from platform import python_version
from uuid import uuid4

from repair_assistant.config import (
    CHANNEL_K,
    FINAL_K,
    FUSION_K,
    RETRIEVAL_MODES,
    RRF_CONSTANT,
    within_root,
)
from repair_assistant.embeddings import Encoder
from repair_assistant.generation import MAX_INPUT, MAX_OUTPUT, PROMPT_SHA256, QWEN_ID, QWEN_REVISION
from repair_assistant.ingest import atomic_write, digest, json_bytes
from repair_assistant.lexical import BM25_PARAMETERS, TOKENIZER_ID
from repair_assistant.rerank import (
    PAIR_LIMIT,
    RERANK_BATCH,
    RERANK_MODEL,
    RERANK_REVISION,
    Reranker,
)
from repair_assistant.retrieval import score_dev
from repair_assistant.vector_store import DenseIndex, IndexManifest


def comparison_config(manifest: IndexManifest, dev_sha256: str, device: str, reranker_adapter: str) -> dict:
    return {
        "schema_version": 1, "modes": RETRIEVAL_MODES, "channel_k": CHANNEL_K, "fusion_k": FUSION_K,
        "rrf_constant": RRF_CONSTANT, "final_k": FINAL_K, "tie_break": "chunk_id_ascending",
        "bm25": {
            "tokenizer": TOKENIZER_ID, "rank_bm25": version("rank-bm25"), "numpy": version("numpy"),
            **BM25_PARAMETERS,
        },
        "reranker": {
            "model": RERANK_MODEL, "revision": RERANK_REVISION, "pair_limit": PAIR_LIMIT,
            "batch_size": RERANK_BATCH, "adapter": reranker_adapter,
        },
        "index_fingerprint": manifest.fingerprint, "dense": manifest.config.model_dump(),
        "answer": {
            "prompt_sha256": PROMPT_SHA256, "model": QWEN_ID, "revision": QWEN_REVISION,
            "input_cap": MAX_INPUT, "output_cap": MAX_OUTPUT,
        },
        "dev_sha256": dev_sha256, "device": device, "python": python_version(),
    }


def compare_dev(
    root: Path, index: DenseIndex, encoder: Encoder, reranker: Reranker, *,
    expected_dev_sha256: str | None = None,
) -> dict:
    run_id = uuid4().hex
    directory = within_root(root, f"artifacts/dev_comparison_runs/{run_id}")
    directory.mkdir(parents=True, exist_ok=False)
    reports: dict[str, dict] = {}
    for mode in RETRIEVAL_MODES:
        report, payload = score_dev(
            root, index, encoder, mode=mode, reranker=reranker if mode == "hybrid_rerank" else None,
            expected_dev_sha256=expected_dev_sha256,
        )
        path = directory / f"{mode}.jsonl"
        atomic_write(path, payload)
        report["retrieval_path"] = path.relative_to(root.resolve()).as_posix()
        reports[mode] = report

    successful = all(report["status"] == "ok" for report in reports.values())
    config = comparison_config(
        index.manifest, reports["dense"]["dev_sha256"], encoder.device, type(reranker).__name__,
    )
    if len({report["dev_sha256"] for report in reports.values()}) != 1:
        raise ValueError("dev inputs changed between retrieval variants")
    config_sha256 = digest(json_bytes(config))
    freeze_path = directory / "freeze.json"
    if successful:
        atomic_write(freeze_path, json_bytes({"config": config, "config_sha256": config_sha256}))
    outcome = {
        "run_id": run_id, "split": "dev", "status": "ok" if successful else "failed",
        "config": config, "config_sha256": config_sha256, "modes": reports,
        "freeze_path": freeze_path.relative_to(root.resolve()).as_posix() if successful else None,
        "latency_delta_vs_dense_ms": {
            mode: report["mean_query_ms"] - reports["dense"]["mean_query_ms"]
            for mode, report in reports.items() if mode != "dense"
        } if successful else None,
    }
    atomic_write(within_root(root, "artifacts/dev_comparison.json"), json_bytes(outcome))
    return outcome
