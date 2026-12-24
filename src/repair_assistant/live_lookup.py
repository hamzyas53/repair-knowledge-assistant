"""Call the lookup service from the Space server and render only approved evidence."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import Field

from repair_assistant.config import load_config
from repair_assistant.ingest import load_sources
from repair_assistant.pipeline import Answer, AnswerTrace, DisplayClaim, quotable_sentences
from repair_assistant.render import cite, display_text
from repair_assistant.schemas import Contract
from repair_assistant.ui import (
    LARK,
    MISSING,
    QUESTION,
    evidence_chunks,
    evidence_result,
    render_answer,
    result_card,
)

MAX_RESPONSE = 64 * 1024
TIMEOUT_SECONDS = 25
# Server-owned examples as (label, question, model). The exporter stages the same questions.
LIVE_EXAMPLES = {
    "lark-x17": ("X17 on Lark 220", QUESTION, LARK),
    "shared-x17": ("X17 with no model", QUESTION, None),
    "lark-tray-depth": ("Tray depth on Lark 220", MISSING, LARK),
    "lark-long-sheet-preview": (
        "Legal job previews Letter",
        "The print dialog previews Letter for a Legal-size job. "
        "What document setting should I correct?",
        LARK,
    ),
}


class LiveClaim(Contract):
    text: str = Field(min_length=1, max_length=1200)
    evidence_ids: list[str] = Field(min_length=1, max_length=5)


class LiveEvidence(Contract):
    id: str = Field(pattern=r"^CITE-[1-5]$")
    title: str
    source_kind: Literal["synthetic_manual", "synthetic_tickets"]
    physical_page: int | None
    ticket_id: str | None
    passage: str


class LiveResponse(Contract):
    schema_version: Literal[1]
    mode: Literal["live"]
    example_id: str
    # The service sends every other status with an HTTP error code.
    status: Literal["answered", "clarification_needed", "insufficient_evidence"]
    reason_code: str = Field(pattern=r"^[a-z_]{1,40}$")
    message: str | None = Field(max_length=240)
    claims: list[LiveClaim] = Field(max_length=5)
    evidence: list[LiveEvidence] = Field(max_length=5)


class NoRedirect(HTTPRedirectHandler):
    """A redirect would carry the bearer secret to another address."""

    def redirect_request(self, *_):
        return None


class LiveLookup:
    def __init__(
        self, root: Path, url: str, secret: str, *, timeout: float = TIMEOUT_SECONDS
    ) -> None:
        parts = urlsplit(url)
        loopback = parts.scheme == "http" and parts.hostname == "127.0.0.1"
        if not secret or not parts.hostname or not (parts.scheme == "https" or loopback):
            raise ValueError(
                "live lookup needs an HTTPS REPAIR_LOOKUP_URL and REPAIR_LOOKUP_SECRET"
            )
        self.url = url
        self.timeout = timeout
        self._secret = secret
        self._opener = build_opener(NoRedirect)
        config = load_config(root)
        self.sources = {
            source.source_id: source
            for source in load_sources(root, config)
            if source.status == "approved" and source.source_kind.startswith("synthetic")
        }
        self.approved = {
            (
                source.source_kind,
                source.title,
                chunk.physical_page,
                chunk.ticket_id,
                chunk.text,
            ): chunk
            for source in self.sources.values()
            for chunk in evidence_chunks(root, source, config)
        }

    @classmethod
    def from_env(cls, root: Path, env: Mapping[str, str]) -> "LiveLookup | None":
        url, secret = env.get("REPAIR_LOOKUP_URL", ""), env.get("REPAIR_LOOKUP_SECRET", "")
        return cls(root, url, secret) if url or secret else None

    def _fetch(self, example_id: str) -> LiveResponse:
        request = Request(
            self.url,
            data=json.dumps({"example_id": example_id}).encode(),
            headers={
                "Authorization": f"Bearer {self._secret}",
                "Content-Type": "application/json",
            },
        )
        with self._opener.open(request, timeout=self.timeout) as response:
            body = response.read(MAX_RESPONSE + 1)
        if len(body) > MAX_RESPONSE:
            raise ValueError("lookup response is too large")
        return LiveResponse.model_validate_json(body)

    def _render(self, example_id: str, response: LiveResponse) -> str:
        _, question, model = LIVE_EXAMPLES[example_id]
        chunks = {
            item.id: self.approved[
                (item.source_kind, item.title, item.physical_page, item.ticket_id, item.passage)
            ]
            for item in response.evidence
        }
        cited = [key for claim in response.claims for key in claim.evidence_ids]
        if (
            response.example_id != example_id
            or len(chunks) != len(response.evidence)
            or set(cited) != chunks.keys()
            or any(model not in chunk.model_ids for chunk in chunks.values())
            or any(
                len(set(claim.evidence_ids)) != len(claim.evidence_ids)
                or any(
                    claim.text not in quotable_sentences(chunks[key]) for key in claim.evidence_ids
                )
                for claim in response.claims
            )
        ):
            raise ValueError("lookup response disagrees with the approved evidence")
        message = display_text(response.message) if response.message else None
        clarification = response.status == "clarification_needed"
        if clarification and not message:
            raise ValueError("a clarification needs its question")
        answer = Answer(
            status="insufficient_evidence" if clarification else response.status,
            reason_code=response.reason_code,
            claims=[
                DisplayClaim(
                    text=display_text(claim.text),
                    citations=[
                        cite(key, chunks[key], self.sources[chunks[key].source_id])
                        for key in claim.evidence_ids
                    ],
                )
                for claim in response.claims
            ],
            clarifying_question=message if clarification else None,
            message=None if clarification else message,
            trace=AnswerTrace(
                device="lookup-service",
                model_id="unreported",
                revision="unreported",
                context_citations={key: chunk.chunk_id for key, chunk in chunks.items()},
            ),
        )
        note = (
            '<p class="recorded-note"><strong>Live result.</strong> '
            f"“{display_text(question)}” with printer model {'Lark 220' if model else 'unspecified'}. "
            "Returned by the lookup service for this request.</p>"
        )
        # fixture=True omits ranks and timings, which the service does not report.
        return render_answer(
            answer,
            evidence_result("lookup-service", chunks.values()),
            self.sources,
            fixture=True,
            note=note,
        )

    def run(self, example_id: str) -> str:
        if not isinstance(example_id, str) or example_id not in LIVE_EXAMPLES:
            return result_card(
                "error", "Check the live example", "Choose one of the listed examples."
            )
        try:
            return self._render(example_id, self._fetch(example_id))
        except HTTPError as exc:
            exc.close()
            if exc.code == 429:
                return result_card(
                    "error",
                    "Live lookup limit reached",
                    "Try again later, or open a recorded example.",
                )
        except Exception:
            # Keep URLs, credentials and response bodies out of the UI and logs.
            pass
        return result_card(
            "error", "Live lookup unavailable", "Open a recorded example, or try again later."
        )
