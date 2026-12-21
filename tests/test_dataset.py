import json
import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from repair_assistant.cli import main
from repair_assistant.config import within_root
from repair_assistant.dataset import DatasetError, read_jsonl, sha256, validate_dataset
from repair_assistant.schemas import EvidenceKey, Question, Source, Ticket

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = Path("data/evaluation/questions.jsonl")
TICKETS = Path("data/synthetic/tickets.jsonl")


@pytest.fixture
def dataset_copy(tmp_path: Path) -> Path:
    for directory in ("configs", "data"):
        shutil.copytree(ROOT / directory, tmp_path / directory)
    return tmp_path


def test_phase_one_snapshot() -> None:
    result = validate_dataset(ROOT)
    assert result["benchmark"] == "synthetic-only"
    assert result["models"] == ["FIC-LARK-220", "FIC-MICA-410", "FIC-WREN-630"]
    assert result["tickets"] == 60
    assert result["manual_pages"] == 12
    assert result["unresolved_tickets"] == 25
    assert result["questions"] == 48
    assert result["splits"] == {
        "dev": {"total": 12, "answerable": 9, "unanswerable": 3},
        "test": {"total": 36, "answerable": 27, "unanswerable": 9},
    }
    assert result["categories"] == {
        "ambiguous_model": 3,
        "distractor_model": 3,
        "exact_code": 6,
        "manual_lookup": 6,
        "missing_evidence": 6,
        "multi_source": 6,
        "out_of_scope": 3,
        "paraphrased_symptom": 9,
        "ticket_outcome": 6,
    }
    assert len({t.model_id for t in read_jsonl(ROOT / TICKETS, Ticket) if t.error_code == "X17"}) == 3
    assert all(q.split == "test" for q in read_jsonl(ROOT / QUESTIONS, Question) if "X17" in q.question)
    assert result["pending_public_sources"] == result["excluded_public_sources"] == 1


def test_frozen_bytes() -> None:
    fingerprints = json.loads((ROOT / "data/fingerprints.json").read_bytes())
    assert len(fingerprints) == 6
    for name, expected in fingerprints.items():
        path = ROOT / name
        assert b"\r\n" not in path.read_bytes()
        assert sha256(path) == expected


@pytest.mark.parametrize("invalid", [{"synthetic": False}, {"model_id": "EPSON-XP-4200"}, {"symptom": " "}])
def test_ticket_rejects_invalid_fields(invalid: dict[str, object]) -> None:
    first = read_jsonl(ROOT / TICKETS, Ticket)[0].model_dump()
    with pytest.raises(ValidationError):
        Ticket.model_validate(first | invalid)


def test_ticket_requires_nullable_error_code() -> None:
    first = read_jsonl(ROOT / TICKETS, Ticket)[0].model_dump()
    del first["error_code"]
    with pytest.raises(ValidationError, match="error_code"):
        Ticket.model_validate(first)


@pytest.mark.parametrize("selectors", [{}, {"physical_page": 0}, {"physical_page": 1, "ticket_id": "T-1"}])
def test_evidence_rejects_invalid_selectors(selectors: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        EvidenceKey.model_validate({"source_id": "synthetic-manual-lark", **selectors})


def test_public_metadata_cannot_claim_redistribution() -> None:
    manifest = json.loads((ROOT / "data/sources.json").read_bytes())
    pending = next(source for source in manifest if source["status"] == "pending")
    with pytest.raises(ValidationError, match="pending/excluded"):
        Source.model_validate(pending | {"redistribution_allowed": True})


def test_unanswerable_requires_empty_gold_and_facts() -> None:
    questions = read_jsonl(ROOT / QUESTIONS, Question)
    assert all(q.gold_evidence_keys == q.expected_facts == [] for q in questions if not q.expected_answerable)
    negative = next(q for q in questions if not q.expected_answerable)
    with pytest.raises(ValidationError, match="must have no gold or facts"):
        Question.model_validate(negative.model_dump() | {"expected_facts": ["invented answer"]})


@pytest.mark.parametrize(
    ("row", "edit", "message"),
    [
        (0, {"question_id": "Q-02"}, "duplicate question ID"),
        (0, {"gold_evidence_keys": [{"source_id": "synthetic-manual-lark", "physical_page": 99}]},
         "unknown evidence"),
        (2, {"gold_evidence_keys": [{"source_id": "synthetic-tickets", "ticket_id": "LARK-99"}]},
         "unknown evidence"),
        (0, {"gold_evidence_keys": [{"source_id": "synthetic-manual-mica", "physical_page": 1}]},
         "wrong-model evidence"),
        (0, {"expected_facts": ["print anything at 900 pages per minute"]}, "unsupported expected fact"),
        (9, {"issue_group": "queue-address"}, "issue group leaks across splits"),
        (0, {"question": "set the main tray to Legal"}, "evaluation question appears in corpus"),
    ],
)
def test_cross_record_rejection(dataset_copy: Path, row: int, edit: dict, message: str) -> None:
    path = dataset_copy / QUESTIONS
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[row] = json.dumps(json.loads(lines[row]) | edit)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(DatasetError, match=message):
        validate_dataset(dataset_copy)


def test_root_path_rejects_traversal(dataset_copy: Path) -> None:
    with pytest.raises(ValueError, match="escapes repository"):
        within_root(dataset_copy, "../outside.json")


def test_cli_success(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate-data", "--root", str(ROOT)]) == 0
    capture = capsys.readouterr()
    event = json.loads(capture.out)
    assert event["event"] == "data_validated"
    assert event["tickets"] == 60
    assert not capture.err


@pytest.mark.parametrize(
    ("path", "content", "message"),
    [
        (QUESTIONS, b"{}\n", "questions.jsonl:1"),
        (Path("data/sources.json"), b"null\n", "valid array"),
        (TICKETS, None, "source checksum mismatch"),
        (QUESTIONS, None, "fingerprints mismatch"),
    ],
)
def test_cli_reports_invalid_data(
    dataset_copy: Path, capsys: pytest.CaptureFixture[str], path: Path,
    content: bytes | None, message: str,
) -> None:
    target = dataset_copy / path
    target.write_bytes(content if content is not None else b" " + target.read_bytes())
    assert main(["validate-data", "--root", str(dataset_copy)]) == 1
    capture = capsys.readouterr()
    event = json.loads(capture.err)
    assert event["event"] == "validation_failed"
    assert message in event["error"]
    assert not capture.out
