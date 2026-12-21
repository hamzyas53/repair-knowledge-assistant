"""Embedded Chroma storage with a checked corpus and immutable index generations."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import Field

from repair_assistant.config import load_config, within_root
from repair_assistant.embeddings import Encoder, encode_batches
from repair_assistant.ingest import (
    atomic_write,
    bounded_read,
    data_path,
    digest,
    json_bytes,
    load_sources,
)
from repair_assistant.schemas import Chunk, Contract


class IndexConfig(Contract):
    schema_version: Literal[1] = 1
    metric: Literal["cosine"] = "cosine"
    corpus_fingerprint: str
    chunks_sha256: str
    model_id: str
    model_revision: str
    tokenizer: str
    implementation: str
    dimension: int = Field(gt=0)
    max_tokens: int = Field(gt=0)

    def fingerprint(self) -> str:
        return digest(json_bytes(self.model_dump()))


class IndexManifest(Contract):
    collection: str = Field(pattern=r"^repair_dense_[0-9a-f]{32}$")
    config: IndexConfig
    fingerprint: str
    chunks: int = Field(gt=0)
    build_device: str


@dataclass(frozen=True)
class DenseIndex:
    collection: Any
    manifest: IndexManifest
    models: dict[str, set[str]]
    code_models: dict[str, set[str]] = field(default_factory=dict)


def chroma_client(path: Path) -> Any:
    try:
        import chromadb
        from chromadb.config import Settings
    except ImportError as exc:
        raise ValueError("install Chroma in the hosted notebook first") from exc
    return chromadb.PersistentClient(
        path=str(path), settings=Settings(anonymized_telemetry=False, allow_reset=False),
    )


ClientFactory = Callable[[Path], Any]


def model_field(model_id: str) -> str:
    return f"model_{digest(model_id.encode())}"


def chunk_metadata(chunk: Chunk) -> dict[str, bool | str]:
    return {
        "ref": chunk.model_dump_json(exclude={"text"}),
        **dict.fromkeys((model_field(model_id) for model_id in chunk.model_ids), True),
    }


def read_corpus(root: Path, encoder: Encoder) -> tuple[IndexConfig, list[Chunk], dict[str, set[str]]]:
    directory = within_root(root, "artifacts/corpus")
    manifest = json.loads((directory / "manifest.json").read_bytes())
    report = json.loads((directory / "extraction_report.json").read_bytes())
    payload = (directory / "chunks.jsonl").read_bytes()
    settings = manifest["settings"]
    fingerprint = digest(json_bytes({"settings": settings, "sources": manifest["sources"]}))
    checksum = digest(payload)
    if (
        report["status"] != "ok" or report["fingerprint"] != fingerprint
        or manifest["fingerprint"] != fingerprint or manifest["chunks_sha256"] != checksum
    ):
        raise ValueError("invalid or stale corpus artifacts")
    if settings["tokenizer"] != encoder.tokenizer.identity:
        raise ValueError("corpus tokenizer differs from the encoder; rebuild the corpus with this tokenizer")
    config = load_config(root)
    if settings["chunking"] != config.chunking.model_dump():
        raise ValueError("corpus chunking differs from current configuration")
    sources = [source for source in load_sources(root, config) if source.status == "approved"]
    if [source.model_dump() for source in sources] != manifest["sources"]:
        raise ValueError("approved manifest differs from the built corpus")
    models: dict[str, set[str]] = {}
    for source in sources:
        assert source.local_path is not None
        if digest(bounded_read(data_path(root, source.local_path))) != source.checksum:
            raise ValueError(f"approved source changed since corpus build: {source.source_id}")
        for model_id, aliases in source.model_aliases.items():
            models.setdefault(model_id, set()).update(aliases)

    chunks = [Chunk.model_validate_json(line) for line in payload.splitlines()]
    if not chunks or len(chunks) != manifest["chunks"] or report["chunks"] != len(chunks):
        raise ValueError("empty corpus or mismatched chunk count")
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("duplicate corpus chunk IDs")
    approved = {source.source_id: source for source in sources}
    for chunk in chunks:
        source = approved.get(chunk.source_id)
        if source is None or (
            chunk.source_path != source.local_path or chunk.source_revision != source.revision
            or chunk.source_sha256 != source.checksum or chunk.source_kind != source.source_kind
            or not chunk.model_ids or set(chunk.model_ids) - set(source.model_ids)
            or chunk.locator() != chunk.evidence_key
        ):
            raise ValueError(f"chunk provenance disagrees with manifest: {chunk.chunk_id}")
        tokens = encoder.tokenizer.count(chunk.text, True)
        if tokens != chunk.token_count or not 0 < tokens <= min(config.chunking.max_tokens, encoder.max_tokens):
            raise ValueError(f"invalid encoder token count for chunk: {chunk.chunk_id}")
    stamp = IndexConfig(
        corpus_fingerprint=fingerprint, chunks_sha256=checksum, model_id=encoder.model_id,
        model_revision=encoder.revision, tokenizer=encoder.tokenizer.identity,
        implementation=encoder.implementation, dimension=encoder.dimension, max_tokens=encoder.max_tokens,
    )
    return stamp, chunks, models


def checked_collection(client: Any, manifest: IndexManifest, config: IndexConfig) -> Any:
    if manifest.config != config or manifest.fingerprint != config.fingerprint():
        raise ValueError("stale index fingerprint; use build-index --rebuild to replace it intentionally")
    collection = client.get_collection(manifest.collection, embedding_function=None)
    if (
        collection.metadata != {"fingerprint": manifest.fingerprint}
        or collection.configuration["hnsw"]["space"] != "cosine"
        or collection.count() != manifest.chunks
    ):
        raise ValueError("index collection configuration or count disagrees with manifest")
    return collection


def build_index(
    root: Path, encoder: Encoder, *, rebuild: bool = False, client_factory: ClientFactory = chroma_client,
) -> IndexManifest:
    config, chunks, _ = read_corpus(root, encoder)
    directory = within_root(root, "artifacts/index")
    directory.mkdir(parents=True, exist_ok=True)
    pointer = directory / "index.json"
    lock = directory / ".build.lock"
    try:
        with lock.open("x"):
            pass
    except FileExistsError as exc:
        raise ValueError("another index build holds the writer lock") from exc
    try:
        client = client_factory(directory)
        if pointer.exists() and not rebuild:
            previous = IndexManifest.model_validate_json(pointer.read_bytes())
            checked_collection(client, previous, config)
            return previous
        manifest = IndexManifest(
            collection=f"repair_dense_{uuid4().hex}", config=config, fingerprint=config.fingerprint(),
            chunks=len(chunks), build_device=encoder.device,
        )
        collection = client.create_collection(
            manifest.collection, embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"fingerprint": manifest.fingerprint},
        )
        texts = [chunk.text for chunk in chunks]
        for start, embeddings in encode_batches(encoder, texts):
            batch = chunks[start:start + len(embeddings)]
            collection.add(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=embeddings,
                documents=[chunk.text for chunk in batch],
                metadatas=[chunk_metadata(chunk) for chunk in batch],
            )
        checked_collection(client, manifest, config)
        atomic_write(pointer, json_bytes(manifest.model_dump()))
        return manifest
    finally:
        lock.unlink()


def open_index(
    root: Path, encoder: Encoder, *, client_factory: ClientFactory = chroma_client,
) -> DenseIndex:
    config, chunks, models = read_corpus(root, encoder)
    directory = within_root(root, "artifacts/index")
    manifest = IndexManifest.model_validate_json((directory / "index.json").read_bytes())
    if manifest.chunks != len(chunks):
        raise ValueError("index chunk count disagrees with corpus")
    code_models: dict[str, set[str]] = {}
    for chunk in chunks:
        if chunk.error_code:
            code_models.setdefault(chunk.error_code, set()).update(chunk.model_ids)
    return DenseIndex(
        checked_collection(client_factory(directory), manifest, config), manifest, models, code_models,
    )
