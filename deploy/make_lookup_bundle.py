"""Export the prompt, approved passages and staged examples for the lookup function."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from deploy.make_space_bundle import ROOT, public_sources
from repair_assistant.config import FINAL_K, load_config
from repair_assistant.generation import SYSTEM_PROMPT
from repair_assistant.ingest import atomic_write, digest, json_bytes, load_sources
from repair_assistant.lexical import bm25_ranks
from repair_assistant.live_lookup import LIVE_EXAMPLES
from repair_assistant.pipeline import CODE_DEFINITION_QUESTION, shared_code
from repair_assistant.schemas import Chunk
from repair_assistant.ui import evidence_chunks

DATA_FILE = "lookup.json"
MANIFEST_FILE = "manifest.json"
FUNCTION = "supabase/functions/repair-lookup"


def stage_example(question: str, model: str | None, chunks: Sequence[Chunk]) -> dict:
    example = {"question": question, "model_id": model, "preflight": None, "evidence_ids": []}
    if model is None:
        code_models: dict[str, set[str]] = {}
        for chunk in chunks:
            if chunk.error_code:
                code_models.setdefault(chunk.error_code, set()).update(chunk.model_ids)
        if not shared_code(question, code_models):
            raise ValueError("an example without a model must ask about a shared code")
        return {**example, "preflight": "ambiguous_model"}

    pool = [chunk for chunk in chunks if model in chunk.model_ids]
    ranked = [chunk_id for chunk_id, _ in bm25_ranks(question, pool)]
    required: set[str] = set()
    if match := CODE_DEFINITION_QUESTION.fullmatch(question):
        required = {
            chunk.chunk_id
            for chunk in pool
            if chunk.source_kind == "synthetic_manual" and chunk.error_code == match[1].upper()
        }
        if not 1 <= len(required) <= FINAL_K:
            raise ValueError("a code example needs its manual definition in the context")
    others = [chunk_id for chunk_id in ranked if chunk_id not in required]
    kept = required.union(others[: FINAL_K - len(required)])
    return {**example, "evidence_ids": [chunk_id for chunk_id in ranked if chunk_id in kept]}


def build_lookup(root: Path) -> dict[str, bytes]:
    approved = public_sources(root)["data/sources.json"]
    config = load_config(root)
    evidence = {}
    chunks = []
    for source in load_sources(root, config):
        if source.status != "approved":
            continue
        for chunk in evidence_chunks(root, source, config):
            chunks.append(chunk)
            evidence[chunk.chunk_id] = {
                "source_id": source.source_id,
                "title": source.title,
                "revision": source.revision,
                "source_kind": source.source_kind,
                "model_ids": chunk.model_ids,
                "locator": chunk.evidence_key,
                "physical_page": chunk.physical_page,
                "ticket_id": chunk.ticket_id,
                # The claim checks need the code and whether a passage starts mid-body.
                "error_code": chunk.error_code,
                "body_start": chunk.body_start,
                "passage": chunk.text,
            }
    if len(evidence) != len(chunks):
        raise ValueError("duplicate chunk ID")
    data = json_bytes(
        {
            "evidence": evidence,
            "examples": {
                name: stage_example(question, model, chunks)
                for name, (_, question, model) in LIVE_EXAMPLES.items()
            },
            "system_prompt": SYSTEM_PROMPT,
        }
    )
    manifest = json_bytes(
        {"schema": 1, "source_fingerprint": digest(approved), "files": {DATA_FILE: digest(data)}}
    )
    return {DATA_FILE: data, MANIFEST_FILE: manifest}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / FUNCTION)
    args = parser.parse_args()
    files = build_lookup(ROOT)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        atomic_write(args.output / name, content)
    print(f"Lookup manifest SHA-256 {digest(files[MANIFEST_FILE])}")


if __name__ == "__main__":
    main()
