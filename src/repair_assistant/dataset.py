"""Offline integrity checks for the frozen, synthetic-only phase-1 benchmark."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, TypeAdapter, ValidationError

from repair_assistant.config import load_config, within_root
from repair_assistant.schemas import ManualFixture, Question, Source, Ticket

T = TypeVar("T", bound=BaseModel)


class DatasetError(ValueError):
    """Invalid data, schema, provenance, or freeze."""


@dataclass(frozen=True)
class Evidence:
    model_id: str
    issue_group: str
    text: str


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path, schema: type[T]) -> list[T]:
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            records.append(schema.model_validate_json(line))
        except ValidationError as exc:
            raise DatasetError(f"{path.name}:{number}: {exc}") from exc
    return records


def require(condition: bool, message: str) -> None:
    if not condition:
        raise DatasetError(message)


def normalized(text: str) -> str:
    return " ".join(text.casefold().split())


def validate_dataset(root: Path) -> dict[str, Any]:
    try:
        return _validate(root.resolve())
    except DatasetError:
        raise
    except (OSError, ValueError) as exc:
        raise DatasetError(str(exc)) from exc


def _validate(root: Path) -> dict[str, Any]:
    config = load_config(root)
    sources_path = within_root(root, config.sources)
    questions_path = within_root(root, config.questions)
    sources = TypeAdapter(list[Source]).validate_json(sources_path.read_bytes())
    require(len({s.source_id for s in sources}) == len(sources), "duplicate source ID")
    require(2 <= sum(s.source_kind == "public_manual" for s in sources) <= 4, "expected 2-4 public candidates")
    require(all(s.status != "approved" for s in sources if s.source_kind == "public_manual"),
            "phase-1 synthetic freeze cannot include approved public manuals")

    registry: dict[tuple[str, int | str], Evidence] = {}
    frozen = {config.sources: sha256(sources_path), config.questions: sha256(questions_path)}
    models: set[str] = set()
    tickets_by_model: Counter[str] = Counter()
    ticket_ids: set[str] = set()
    manual_models: set[str] = set()
    corpus_text: list[str] = []
    unresolved = 0
    ticket_sources = 0
    for source in sources:
        if source.status != "approved":
            continue
        assert source.local_path is not None
        path = within_root(root, source.local_path)
        actual = sha256(path)
        require(actual == source.checksum, f"source checksum mismatch: {source.source_id}")
        require(source.local_path not in frozen, "duplicate source path")
        frozen[source.local_path] = actual
        models.update(source.model_ids)
        if source.source_kind == "synthetic_manual":
            fixture = ManualFixture.model_validate_json(path.read_text(encoding="utf-8"))
            require(fixture.source_id == source.source_id and source.model_ids == [fixture.model_id],
                    f"manual identity mismatch: {source.source_id}")
            require(fixture.model_id not in manual_models, "more than one fixture per model")
            manual_models.add(fixture.model_id)
            for page in fixture.pages:
                text = f"{page.heading} {page.error_code or ''} {page.text}"
                registry[(source.source_id, page.physical_page)] = Evidence(
                    fixture.model_id, page.issue_group, text
                )
                corpus_text.append(text)
        elif source.source_kind == "synthetic_tickets":
            ticket_sources += 1
            for ticket in read_jsonl(path, Ticket):
                require(ticket.model_id in source.model_ids, f"unknown ticket model: {ticket.model_id}")
                require(ticket.ticket_id not in ticket_ids, f"duplicate ticket ID: {ticket.ticket_id}")
                ticket_ids.add(ticket.ticket_id)
                tickets_by_model[ticket.model_id] += 1
                unresolved += not ticket.resolved
                text = f"{ticket.error_code or ''} {ticket.symptom} {ticket.recorded_outcome}"
                registry[(source.source_id, ticket.ticket_id)] = Evidence(
                    ticket.model_id, ticket.issue_group, text
                )
                corpus_text.append(text)

    require(len(models) == 3 and manual_models == models, "expected exactly three fictional manual models")
    require(ticket_sources == 1, "expected one synthetic ticket source")
    require(dict(tickets_by_model) == dict.fromkeys(models, 20), "expected 20 tickets per model")
    require(unresolved > 0, "expected unresolved ticket examples")
    questions = read_jsonl(questions_path, Question)
    require(len(questions) == 48, "expected 48 questions")
    require(len({q.question_id for q in questions}) == 48, "duplicate question ID")
    require(len({normalized(q.question) for q in questions}) == 48, "duplicate question text")
    split_counts = Counter((q.split, q.expected_answerable) for q in questions)
    require(split_counts == {("dev", True): 9, ("dev", False): 3, ("test", True): 27, ("test", False): 9},
            "unexpected split/answerability counts")
    groups: dict[str, str] = {}
    categories = Counter(q.category for q in questions)
    require(categories == {
        "exact_code": 6, "paraphrased_symptom": 9, "distractor_model": 3,
        "multi_source": 6, "ticket_outcome": 6, "manual_lookup": 6,
        "missing_evidence": 6, "ambiguous_model": 3, "out_of_scope": 3,
    }, "unexpected category counts")
    for question in questions:
        require(question.model_id is None or question.model_id in models,
                f"unknown question model: {question.question_id}")
        require(groups.setdefault(question.issue_group, question.split) == question.split,
                f"issue group leaks across splits: {question.issue_group}")
        require(not any(normalized(question.question) in normalized(text) for text in corpus_text),
                f"evaluation question appears in corpus: {question.question_id}")
        evidence = []
        for key in question.gold_evidence_keys:
            require(key.identity() in registry, f"unknown evidence: {question.question_id}: {key.identity()}")
            item = registry[key.identity()]
            require(item.model_id == question.model_id, f"wrong-model evidence: {question.question_id}")
            require(item.issue_group == question.issue_group, f"wrong-group evidence: {question.question_id}")
            evidence.append(item)
        for fact in question.expected_facts:
            require(any(normalized(fact) in normalized(item.text) for item in evidence),
                    f"unsupported expected fact: {question.question_id}: {fact}")
        for item in evidence:
            require(any(normalized(fact) in normalized(item.text) for fact in question.expected_facts),
                    f"gold evidence has no expected fact: {question.question_id}")
    fingerprints = json.loads(within_root(root, config.fingerprints).read_text(encoding="utf-8"))
    require(fingerprints == frozen, "finalized file fingerprints mismatch")
    return {
        "benchmark": "synthetic-only",
        "models": sorted(models),
        "tickets": len(ticket_ids),
        "unresolved_tickets": unresolved,
        "manual_pages": sum(isinstance(key[1], int) for key in registry),
        "questions": len(questions),
        "splits": {
            split: {"total": sum(q.split == split for q in questions),
                    "answerable": split_counts[split, True], "unanswerable": split_counts[split, False]}
            for split in ("dev", "test")
        },
        "categories": dict(sorted(categories.items())),
        "pending_public_sources": sum(s.status == "pending" for s in sources),
        "excluded_public_sources": sum(s.status == "excluded" for s in sources),
        "fingerprints_verified": len(frozen),
    }
