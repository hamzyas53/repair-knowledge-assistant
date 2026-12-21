"""Build a deterministic corpus from explicitly approved local sources."""

import hashlib
import json
from dataclasses import dataclass
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zlib import error as DecompressionError

from pydantic import TypeAdapter
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from repair_assistant.chunking import OFFLINE_TOKENIZER, Tokenizer, chunk_text, normalize
from repair_assistant.config import ChunkingConfig, Config, load_config, within_root
from repair_assistant.dataset import DatasetError
from repair_assistant.schemas import Chunk, EvidenceKey, ManualFixture, Source, Ticket

MAX_SOURCE_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 500
MAX_PAGE_STREAM_BYTES = 2 * 1024 * 1024
MAX_PAGE_CHARS = 100_000
MAX_PDF_CHARS = 2_000_000
FORMATS = {"synthetic_manual": ".json", "synthetic_tickets": ".jsonl", "public_manual": ".pdf"}


@dataclass(frozen=True)
class EvidenceUnit:
    key: EvidenceKey
    text: str
    model_ids: list[str]
    printed_page_label: str | None = None
    section: str | None = None
    error_code: str | None = None


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def bounded_read(path: Path) -> bytes:
    if not path.is_file():
        raise DatasetError("missing or non-regular file")
    with path.open("rb") as stream:
        data = stream.read(MAX_SOURCE_BYTES + 1)
    if not data or len(data) > MAX_SOURCE_BYTES:
        raise DatasetError(f"unsupported file size (must be 1–{MAX_SOURCE_BYTES} bytes)")
    return data


def data_path(root: Path, relative: str) -> Path:
    parts = Path(relative).parts
    if "\\" in relative or ":" in relative or ".." in parts:
        raise DatasetError("expected a repo-relative data path without traversal")
    if parts[:1] != ("data",) or (root / "data").is_symlink():
        raise DatasetError("expected a path under the project data/ directory")
    path = within_root(root, relative)
    data_root = within_root(root, "data")
    if not path.is_relative_to(data_root) or path.is_relative_to(data_root / "evaluation"):
        raise DatasetError("path must be under data/ and outside evaluation/")
    return path


def load_sources(root: Path, config: Config) -> list[Source]:
    path = data_path(root, config.sources)
    sources = TypeAdapter(list[Source]).validate_json(bounded_read(path))
    if len({source.source_id for source in sources}) != len(sources):
        raise DatasetError("duplicate source ID")
    return sorted(sources, key=lambda source: source.source_id)


def pdf_units(source: Source, data: bytes) -> tuple[list[EvidenceUnit], list[int]]:
    try:
        reader = PdfReader(BytesIO(data), strict=True)
        if reader.is_encrypted:
            raise DatasetError("encrypted PDF")
        if not 1 <= len(reader.pages) <= MAX_PDF_PAGES:
            raise DatasetError(f"unsupported PDF page count (must be 1–{MAX_PDF_PAGES})")
        labels = reader.page_labels if "/PageLabels" in reader.root_object else None
        units, skipped = [], []
        total_chars = 0
        for number, page in enumerate(reader.pages, 1):
            content = page.get_contents()
            if content is not None and len(content.get_data()) > MAX_PAGE_STREAM_BYTES:
                raise DatasetError(f"PDF page {number} exceeds the decoded content stream size limit")
            raw = page.extract_text() or ""
            total_chars += len(raw)
            if len(raw) > MAX_PAGE_CHARS or total_chars > MAX_PDF_CHARS:
                raise DatasetError(f"PDF page {number} exceeds the extracted text size limit")
            body = normalize(raw)
            if not body:
                skipped.append(number)
                continue
            units.append(EvidenceUnit(
                EvidenceKey(source_id=source.source_id, physical_page=number), body,
                source.model_ids, printed_page_label=labels[number - 1] if labels else None,
            ))
    except DatasetError:
        raise
    except (PyPdfError, DecompressionError, RecursionError, ValueError, TypeError, KeyError,
            IndexError, NotImplementedError) as exc:
        raise DatasetError(f"invalid PDF ({type(exc).__name__})") from exc
    return units, skipped


def source_units(
    root: Path, source: Source, config: Config,
) -> tuple[Path, list[EvidenceUnit], list[int]]:
    if source.status != "approved" or source.local_path is None:
        raise DatasetError(f"source is not approved: {source.source_id}")
    path = data_path(root, source.local_path)
    reserved = (config.sources, config.questions, config.fingerprints)
    if path in {within_root(root, item) for item in reserved}:
        raise DatasetError("source path refers to a manifest or evaluation file")
    if path.suffix.casefold() != FORMATS[source.source_kind]:
        raise DatasetError("unsupported source extension for manifest kind")
    data = bounded_read(path)
    if digest(data) != source.checksum:
        raise DatasetError("source checksum mismatch")

    if source.source_kind == "public_manual":
        units, skipped = pdf_units(source, data)
        return path, units, skipped
    if source.source_kind == "synthetic_manual":
        manual = ManualFixture.model_validate_json(data)
        if manual.source_id != source.source_id or [manual.model_id] != source.model_ids:
            raise DatasetError("manual identity disagrees with manifest")
        return path, [
            EvidenceUnit(
                EvidenceKey(source_id=source.source_id, physical_page=page.physical_page),
                normalize(page.text), source.model_ids, section=normalize(page.heading),
                error_code=page.error_code,
            ) for page in manual.pages
        ], []

    units = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        try:
            ticket = Ticket.model_validate_json(line)
        except ValueError as exc:
            raise DatasetError(f"invalid ticket on line {number}") from exc
        if ticket.model_id not in source.model_ids:
            raise DatasetError(f"ticket model is missing from manifest on line {number}")
        units.append(EvidenceUnit(
            EvidenceKey(source_id=source.source_id, ticket_id=ticket.ticket_id),
            normalize(f"Symptom: {ticket.symptom}\nRecorded outcome: {ticket.recorded_outcome}"),
            [ticket.model_id], error_code=ticket.error_code,
        ))
    return path, units, []


def unit_chunks(
    source: Source, unit: EvidenceUnit, tokenizer: Tokenizer, settings: ChunkingConfig,
) -> list[Chunk]:
    lines = [f"Model: {', '.join(unit.model_ids)}"]
    synthetic = source.source_kind != "public_manual"
    if synthetic:
        lines.append("SYNTHETIC")
    if unit.section:
        lines.append(f"Section: {unit.section}")
    if unit.error_code:
        lines.append(f"Code: {unit.error_code}")
    prefix = normalize("\n".join(lines)) + "\n\n"
    key = unit.key.locator()
    chunks = []
    for ordinal, window in enumerate(chunk_text(unit.text, prefix, tokenizer, settings), 1):
        identity = [source.source_id, source.checksum, source.revision, key, ordinal]
        chunks.append(Chunk(
            **unit.key.model_dump(), evidence_key=key, chunk_id=digest(json_bytes(identity)),
            source_path=source.local_path, source_revision=source.revision,
            source_sha256=source.checksum, source_kind=source.source_kind,
            model_ids=unit.model_ids, model_aliases={m: source.model_aliases[m] for m in unit.model_ids},
            synthetic=synthetic, printed_page_label=unit.printed_page_label, section=unit.section,
            error_code=unit.error_code, ordinal=ordinal, body_start=window.start, body_end=window.end,
            text=window.text, token_count=window.tokens,
        ))
    return chunks


def atomic_write(path: Path, contents: bytes) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
    try:
        staging.write_bytes(contents)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def build_corpus(root: Path, tokenizer: Tokenizer = OFFLINE_TOKENIZER) -> dict:
    config = load_config(root)
    sources = load_sources(root, config)
    output = within_root(root, "artifacts/corpus")
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".build.lock"
    try:
        with lock.open("x"):
            pass
    except FileExistsError as exc:
        raise DatasetError("corpus directory is locked by another build") from exc
    try:
        return _build(root, config, sources, output, tokenizer)
    finally:
        lock.unlink()


def _build(
    root: Path, config: Config, sources: list[Source], output: Path, tokenizer: Tokenizer,
) -> dict:
    report: dict = {"sources": [], "errors": [], "skips": []}
    chunks: list[Chunk] = []
    approved = []
    seen_paths: set[Path] = set()
    seen_keys: set[str] = set()
    seen_ids: set[str] = set()
    for source in sources:
        if source.status != "approved":
            report["skips"].append({"source_id": source.source_id, "reason": source.status})
            continue
        try:
            path, units, skipped = source_units(root, source, config)
            report["skips"].extend({
                "source_id": source.source_id, "physical_page": page, "reason": "no_extractable_text",
            } for page in skipped)
            if not units:
                raise DatasetError("source contains no extractable evidence")
            keys = {unit.key.locator() for unit in units}
            if path in seen_paths or len(keys) != len(units) or seen_keys & keys:
                raise DatasetError("duplicate source path or evidence key")
            source_chunks = [
                chunk for unit in units for chunk in unit_chunks(source, unit, tokenizer, config.chunking)
            ]
            ids = {chunk.chunk_id for chunk in source_chunks}
            if len(ids) != len(source_chunks) or seen_ids & ids:
                raise DatasetError("duplicate chunk ID")
        except (ValueError, OSError) as exc:
            report["errors"].append({"source_id": source.source_id, "error": str(exc)})
            continue
        seen_paths.add(path)
        seen_keys.update(keys)
        seen_ids.update(ids)
        chunks.extend(source_chunks)
        approved.append(source.model_dump())
        report["sources"].append({
            "source_id": source.source_id, "evidence_units": len(units), "chunks": len(source_chunks),
        })

    if not chunks and not report["errors"]:
        report["errors"].append({"error": "no approved chunks"})
    if report["errors"]:
        report["status"] = "failed"
        atomic_write(output / "extraction_report.json", json_bytes(report))
        raise DatasetError(f"corpus build rejected {len(report['errors'])} input(s); see extraction_report.json")

    settings = {
        "schema_version": 1, "tokenizer": tokenizer.identity,
        "chunking": config.chunking.model_dump(), "pypdf_version": version("pypdf"),
    }
    fingerprint = digest(json_bytes({"settings": settings, "sources": approved}))
    payload = b"".join(json_bytes(chunk.model_dump()) for chunk in chunks)
    report.update(status="ok", evidence_units=len(seen_keys), chunks=len(chunks), fingerprint=fingerprint)
    manifest = {
        "fingerprint": fingerprint, "chunks_sha256": digest(payload), "chunks": len(chunks),
        "evidence_units": len(seen_keys), "settings": settings, "sources": approved,
        "synthetic_only": all(chunk.synthetic for chunk in chunks),
        "redistribution_allowed": all(source["redistribution_allowed"] for source in approved),
    }
    atomic_write(output / "chunks.jsonl", payload)
    atomic_write(output / "extraction_report.json", json_bytes(report))
    atomic_write(output / "manifest.json", json_bytes(manifest))
    return manifest


def inspect_evidence(root: Path, key: EvidenceKey) -> dict:
    config = load_config(root)
    for source in load_sources(root, config):
        if source.source_id == key.source_id:
            _, units, skipped = source_units(root, source, config)
            for unit in units:
                if unit.key.identity() == key.identity():
                    return {
                        **key.model_dump(), "evidence_key": key.locator(), "source_path": source.local_path,
                        "revision": source.revision, "checksum": source.checksum,
                        "model_ids": unit.model_ids, "printed_page_label": unit.printed_page_label,
                        "section": unit.section, "error_code": unit.error_code, "text": unit.text,
                    }
            if key.physical_page in skipped:
                raise DatasetError(f"no extractable text on {key.locator()}")
            break
    raise DatasetError(f"unknown evidence: {key.source_id} / {key.locator()}")
