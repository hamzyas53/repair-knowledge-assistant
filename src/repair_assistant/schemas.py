"""Strict data contracts; semantic cross-record validation lives in dataset.py."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class Source(Contract):
    source_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    source_kind: Literal["synthetic_manual", "synthetic_tickets", "public_manual"]
    model_ids: list[str] = Field(min_length=1)
    model_aliases: dict[str, list[str]]
    url: str | None
    revision: str = Field(min_length=1)
    checksum: str | None = Field(pattern=r"^[a-f0-9]{64}$")
    local_path: str | None
    permission_note: str = Field(min_length=1)
    redistribution_allowed: bool
    status: Literal["approved", "pending", "excluded"]
    metadata_reference_urls: list[str]

    @model_validator(mode="after")
    def check_provenance(self) -> "Source":
        if set(self.model_aliases) != set(self.model_ids):
            raise ValueError("aliases must cover exactly the declared model IDs")
        if len(set(self.model_ids)) != len(self.model_ids):
            raise ValueError("duplicate source model IDs")
        if self.source_kind.startswith("synthetic"):
            if self.status != "approved" or not self.redistribution_allowed or self.url:
                raise ValueError("original synthetic source must be approved for this corpus")
            if not all(model.startswith("FIC-") for model in self.model_ids):
                raise ValueError("synthetic model IDs need FIC- prefix")
        else:
            if not self.url or not self.url.startswith("https://"):
                raise ValueError("public source needs an HTTPS URL")
            if any(model.startswith("FIC-") for model in self.model_ids):
                raise ValueError("public model cannot have fictional ID")
        if self.status == "approved":
            if not self.checksum or not self.local_path:
                raise ValueError("approved source needs path and checksum")
        elif self.checksum or self.local_path or self.redistribution_allowed:
            raise ValueError("pending/excluded source cannot be acquired or redistributable")
        return self


class Ticket(Contract):
    model_id: str = Field(pattern=r"^FIC-[A-Z0-9-]+$")
    ticket_id: str = Field(min_length=1)
    error_code: str | None
    symptom: str = Field(min_length=1)
    recorded_outcome: str = Field(min_length=1)
    resolved: bool
    synthetic: Literal[True]
    issue_group: str = Field(min_length=1)


class ManualPage(Contract):
    physical_page: int = Field(ge=1)
    issue_group: str = Field(min_length=1)
    heading: str = Field(min_length=1)
    error_code: str | None
    text: str = Field(min_length=1)


class ManualFixture(Contract):
    source_id: str = Field(min_length=1)
    model_id: str = Field(pattern=r"^FIC-[A-Z0-9-]+$")
    label: Literal["SYNTHETIC"]
    pages: list[ManualPage] = Field(min_length=1)

    @model_validator(mode="after")
    def check_pages(self) -> "ManualFixture":
        if [page.physical_page for page in self.pages] != list(range(1, len(self.pages) + 1)):
            raise ValueError("physical page ordinals must be consecutive and one-based")
        return self


class EvidenceKey(Contract):
    source_id: str = Field(min_length=1)
    physical_page: int | None = Field(default=None, ge=1)
    ticket_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def check_selector(self) -> "EvidenceKey":
        if (self.physical_page is None) == (self.ticket_id is None):
            raise ValueError("provide exactly one physical_page or ticket_id")
        return self

    def identity(self) -> tuple[str, int | str]:
        if self.physical_page is not None:
            return self.source_id, self.physical_page
        assert self.ticket_id is not None
        return self.source_id, self.ticket_id

    def locator(self) -> str:
        if self.ticket_id is not None:
            return self.ticket_id
        return f"{self.source_id}#page={self.physical_page}"


class Chunk(EvidenceKey):
    chunk_id: str
    evidence_key: str
    source_path: str
    source_revision: str
    source_sha256: str
    source_kind: Literal["synthetic_manual", "synthetic_tickets", "public_manual"]
    model_ids: list[str]
    model_aliases: dict[str, list[str]]
    synthetic: bool
    printed_page_label: str | None = None
    section: str | None = None
    error_code: str | None = None
    ordinal: int = Field(ge=1)
    body_start: int = Field(ge=0)
    body_end: int = Field(ge=1)
    text: str = Field(min_length=1)
    token_count: int = Field(ge=1)


Category = Literal[
    "exact_code", "paraphrased_symptom", "distractor_model", "multi_source",
    "ticket_outcome", "manual_lookup", "missing_evidence", "ambiguous_model", "out_of_scope",
]


class Question(Contract):
    question_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    model_id: str | None = None
    category: Category
    split: Literal["dev", "test"]
    expected_answerable: bool
    gold_evidence_keys: list[EvidenceKey]
    expected_facts: list[str]
    reason: str = Field(min_length=1)
    issue_group: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_labels(self) -> "Question":
        negative = self.category in {"missing_evidence", "ambiguous_model", "out_of_scope"}
        if self.expected_answerable == negative:
            raise ValueError("category does not match answerability")
        if self.expected_answerable:
            if not self.model_id or not self.gold_evidence_keys or not self.expected_facts:
                raise ValueError("answerable question requires model, facts and evidence")
            if any(not fact.strip() for fact in self.expected_facts):
                raise ValueError("expected facts must not be empty")
        elif self.gold_evidence_keys or self.expected_facts:
            raise ValueError("unanswerable questions must have no gold or facts")
        if len({key.identity() for key in self.gold_evidence_keys}) != len(self.gold_evidence_keys):
            raise ValueError("duplicate gold evidence key")
        if self.category == "multi_source" and len({k.source_id for k in self.gold_evidence_keys}) < 2:
            raise ValueError("multi-source question requires distinct sources")
        return self
