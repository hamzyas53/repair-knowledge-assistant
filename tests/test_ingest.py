import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
from pypdf import PdfWriter

from repair_assistant.chunking import Tokenizer
from repair_assistant.cli import main
from repair_assistant.dataset import DatasetError
from repair_assistant.ingest import build_corpus, digest, inspect_evidence
from repair_assistant.schemas import Chunk, EvidenceKey

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "tests/fixtures/synthetic-guide.pdf"
MANIFEST = Path("data/sources.json")
OUTPUT = Path("artifacts/corpus")
PUBLIC_PATH = "data/public/synthetic-guide.pdf"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    for name in ("data", "configs"):
        shutil.copytree(ROOT / name, tmp_path / name)
    return tmp_path


def read_chunks(repo: Path) -> list[Chunk]:
    return [
        Chunk.model_validate_json(line)
        for line in (repo / OUTPUT / "chunks.jsonl").read_bytes().splitlines()
    ]


def add_pdf(repo: Path, data: bytes, **overrides: object) -> None:
    rows = json.loads((repo / MANIFEST).read_bytes())
    path = repo / PUBLIC_PATH
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    rows.append({
        "source_id": "test-synthetic-pdf", "title": "Original test fixture",
        "source_kind": "public_manual", "model_ids": ["TEST-ONE"],
        "model_aliases": {"TEST-ONE": ["Test One"]}, "url": "https://example.invalid/test",
        "revision": "fixture-1", "checksum": digest(data), "local_path": PUBLIC_PATH,
        "permission_note": "Original local test fixture only", "redistribution_allowed": False,
        "status": "approved", "metadata_reference_urls": [],
        **overrides,
    })
    (repo / MANIFEST).write_text(json.dumps(rows), encoding="utf-8")


def test_synthetic_build_idempotence_and_isolation(repo: Path) -> None:
    (repo / "data/evaluation/questions.jsonl").unlink()
    first = build_corpus(repo)
    saved = {p.name: p.read_bytes() for p in (repo / OUTPUT).iterdir()}
    assert first == build_corpus(repo)
    assert saved == {p.name: p.read_bytes() for p in (repo / OUTPUT).iterdir()}
    chunks = read_chunks(repo)
    assert len(chunks) == len({c.chunk_id for c in chunks}) == 72
    assert Counter(c.source_kind for c in chunks) == {"synthetic_tickets": 60, "synthetic_manual": 12}
    assert all(c.synthetic and "SYNTHETIC" in c.text for c in chunks)
    assert all(c.evidence_key == c.locator() for c in chunks)
    assert first["chunks_sha256"] == digest(saved["chunks.jsonl"])
    assert first["synthetic_only"]


def test_pdf_preserves_physical_and_printed_labels(repo: Path) -> None:
    add_pdf(repo, PDF.read_bytes())
    manifest = build_corpus(repo)
    pages = [c for c in read_chunks(repo) if c.source_kind == "public_manual"]
    assert [(p.physical_page, p.printed_page_label) for p in pages] == [(1, "A-1"), (3, "B-1")]
    assert "Z-17/A" in pages[0].text and "P.N-24" not in pages[0].text
    assert "P.N-24" in pages[1].text and "Z-17/A" not in pages[1].text
    assert pages[1].model_aliases == {"TEST-ONE": ["Test One"]}
    assert not manifest["redistribution_allowed"]
    report = json.loads((repo / OUTPUT / "extraction_report.json").read_bytes())
    assert {"source_id": "test-synthetic-pdf", "physical_page": 2, "reason": "no_extractable_text"} in report["skips"]
    key = EvidenceKey(source_id="test-synthetic-pdf", physical_page=3)
    assert inspect_evidence(repo, key)["evidence_key"] == "test-synthetic-pdf#page=3"
    with pytest.raises(DatasetError, match="no extractable text"):
        inspect_evidence(repo, key.model_copy(update={"physical_page": 2}))


def test_source_and_tokenizer_changes_invalidate_fingerprint(repo: Path) -> None:
    original = build_corpus(repo)
    fake = Tokenizer("test-char-counter", lambda text, special: len(text) + (2 if special else 0))
    changed = build_corpus(repo, fake)
    assert changed["fingerprint"] != original["fingerprint"]
    long_records = [c for c in read_chunks(repo) if c.ticket_id == "LARK-01"]
    assert len(long_records) > 1
    assert all(c.token_count == len(c.text) + 2 <= 180 for c in long_records)
    rows = json.loads((repo / MANIFEST).read_bytes())
    source = next(s for s in rows if s["source_id"] == "synthetic-manual-lark")
    path = repo / source["local_path"]
    path.write_bytes(path.read_bytes() + b"\n")
    source["checksum"] = digest(path.read_bytes())
    (repo / MANIFEST).write_text(json.dumps(rows), encoding="utf-8")
    assert build_corpus(repo)["fingerprint"] != original["fingerprint"]


@pytest.mark.parametrize(("change", "error"), [
    ({"local_path": "data/../data/public/synthetic-guide.pdf"}, "without traversal"),
    ({"local_path": "../outside.pdf"}, "without traversal"),
    ({"local_path": "data/evaluation/questions.jsonl"}, "outside evaluation"),
    ({"local_path": "data/public/wrong.txt"}, "unsupported source extension"),
    ({"local_path": "data/public/missing.pdf"}, "missing or non-regular"),
    ({"checksum": "0" * 64}, "checksum mismatch"),
])
def test_bad_sources_fail_without_replacing_previous_corpus(repo: Path, change: dict, error: str) -> None:
    build_corpus(repo)
    previous = (repo / OUTPUT / "manifest.json").read_bytes()
    add_pdf(repo, PDF.read_bytes(), **change)
    with pytest.raises(DatasetError, match="build rejected"):
        build_corpus(repo)
    report = json.loads((repo / OUTPUT / "extraction_report.json").read_bytes())
    assert error in report["errors"][0]["error"]
    assert report["status"] == "failed"
    assert (repo / OUTPUT / "manifest.json").read_bytes() == previous


@pytest.mark.parametrize(("kind", "error"), [
    ("corrupt", "invalid PDF"),
    ("encrypted", "encrypted PDF"),
    ("blank", "no extractable evidence"),
    ("empty", "unsupported file size"),
    ("oversize", "unsupported file size"),
])
def test_reject_invalid_pdf(repo: Path, kind: str, error: str, monkeypatch: pytest.MonkeyPatch) -> None:
    writer = PdfWriter()
    if kind in {"encrypted", "blank"}:
        writer.add_blank_page(100, 100)
    if kind == "encrypted":
        writer.encrypt("fixture-password")
    bad_pdf = repo / "bad.pdf"
    writer.write(bad_pdf)
    data = {"empty": b"", "corrupt": b"not a PDF"}.get(kind, bad_pdf.read_bytes())
    add_pdf(repo, data)
    if kind == "oversize":
        monkeypatch.setattr("repair_assistant.ingest.MAX_SOURCE_BYTES", 100_000)
        (repo / PUBLIC_PATH).write_bytes(b"0" * 100_001)
    with pytest.raises(DatasetError, match="build rejected"):
        build_corpus(repo)
    report = json.loads((repo / OUTPUT / "extraction_report.json").read_bytes())
    assert error in report["errors"][0]["error"]
    assert not (repo / OUTPUT / "chunks.jsonl").exists()


def test_cli_build_and_ticket_inspection(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["build-corpus", "--root", str(repo)]) == 0
    assert json.loads(capsys.readouterr().out)["event"] == "corpus_built"
    args = ["inspect-evidence", "synthetic-tickets", "--root", str(repo), "--ticket-id"]
    assert main([*args, "LARK-06"]) == 0
    assert json.loads(capsys.readouterr().out)["evidence_key"] == "LARK-06"
    assert main([*args, "LARK-99"]) == 1
    assert "unknown evidence" in json.loads(capsys.readouterr().err)["error"]


def test_pdf_decoded_page_size_is_bounded(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    add_pdf(repo, PDF.read_bytes())
    monkeypatch.setattr("repair_assistant.ingest.MAX_PAGE_STREAM_BYTES", 1)
    with pytest.raises(DatasetError, match="build rejected"):
        build_corpus(repo)
    report = json.loads((repo / OUTPUT / "extraction_report.json").read_bytes())
    assert "page 1 exceeds the decoded content stream size limit" in report["errors"][0]["error"]
