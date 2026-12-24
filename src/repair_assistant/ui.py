"""Model-free fixtures, request validation and an escaped view of the RAG contract."""

import json
from base64 import b64decode
from binascii import Error as Base64Error
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from hashlib import sha256
from html import escape, unescape
from pathlib import Path

from repair_assistant.chunking import OFFLINE_TOKENIZER
from repair_assistant.config import RETRIEVAL_MODES, Config, RetrievalMode, load_config
from repair_assistant.generation import Completion, Messages
from repair_assistant.image_input import (
    MAX_BYTES,
    ImageInputError,
    OCRWord,
    approved_models,
    confirmed_query,
    extract_image,
    tesseract_ocr,
)
from repair_assistant.ingest import load_sources, source_units, unit_chunks
from repair_assistant.pipeline import Answer, AnswerTrace, DisplayClaim, answer_question
from repair_assistant.render import cite, evidence_details
from repair_assistant.retrieval import Hit, SearchResult
from repair_assistant.schemas import Chunk, Source

MAX_QUESTION = 500
MAX_IMAGE_PAYLOAD = 4 * ((MAX_BYTES + 2) // 3)
LARK = "FIC-LARK-220"
MICA = "FIC-MICA-410"
QUESTION = "What does X17 mean?"
MISSING = "How deep is the Lark 220 with its trays closed?"
EXAMPLES = (
    ("X17 on Lark 220", QUESTION, LARK),
    ("Shared error code", QUESTION, None),
    ("Missing specification", MISSING, LARK),
)
RECORDED_REVISION = "ea27dbb8ae1b29803fc60c84f9e6671adc6844db"
RECORDED_COMMIT = (
    "https://huggingface.co/spaces/hmzysn/repair-knowledge-assistant/commit/" + RECORDED_REVISION
)
STRATEGIES = (
    ("Dense", "dense"),
    ("Hybrid · dense + BM25", "hybrid"),
    ("Hybrid + reranking", "hybrid_rerank"),
)
SAMPLE_IMAGE = "tests/fixtures/ocr/label-02.jpg"
SAMPLE_DIGEST = "07bd334158f72622a5da0c432c999dcc15a0f2b264c8ba51f3da93d8ce9c237b"
AnswerCall = Callable[[str, str | None, RetrievalMode], tuple[Answer, SearchResult | None]]


class FixtureUnavailable(ValueError):
    pass


class RuntimeUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class FixtureGenerator:
    reply: str
    model_id = "ui-fixture"
    revision = "1"
    device = "fixture"
    precision = None
    implementation = "fixed reply"

    def count_tokens(self, messages: Messages) -> int:
        return sum(len(message["content"].split()) for message in messages)

    def generate(self, messages: Messages) -> Completion:
        return Completion(self.reply, len(self.reply.split()))


def evidence_chunks(
    root: Path, source: Source, config: Config, keys: set[str] | None = None
) -> Iterator[Chunk]:
    _, units, _ = source_units(root, source, config)
    for unit in units:
        if keys is None or unit.key.locator() in keys:
            yield from unit_chunks(source, unit, OFFLINE_TOKENIZER, config.chunking)


def evidence_result(run_id: str, chunks: Iterable[Chunk]) -> SearchResult:
    """Carry already selected passages to render_answer without a search."""
    return SearchResult(
        run_id=run_id,
        status="ok",
        index_fingerprint=run_id,
        device=run_id,
        duration_ms=0,
        hits=[Hit(rank=n, cosine_similarity=0, chunk=chunk) for n, chunk in enumerate(chunks, 1)],
    )


def fixture_backend(root: Path) -> AnswerCall:
    config = load_config(root)
    sources = {
        source.source_id: source
        for source in load_sources(root, config)
        if source.status == "approved" and source.source_kind.startswith("synthetic")
    }
    models = approved_models(sources.values())
    locators = {
        "synthetic-manual-lark": {"synthetic-manual-lark#page=2"},
        "synthetic-manual-mica": {"synthetic-manual-mica#page=3"},
        "synthetic-tickets": {"LARK-06"},
    }
    chunks = {}
    for source_id, keys in locators.items():
        for chunk in evidence_chunks(root, sources[source_id], config, keys):
            chunks[chunk.evidence_key] = chunk

    def answer(
        question: str,
        model: str | None,
        mode: RetrievalMode,
    ) -> tuple[Answer, SearchResult | None]:
        x17 = question in (QUESTION, "What does error code X17 mean?") and model in (None, LARK)
        n24 = question == "What does error code N24 mean?" and model == MICA
        if not (x17 or n24 or (question == MISSING and model in (None, LARK))):
            raise FixtureUnavailable

        passages = {
            LARK: ("synthetic-manual-lark#page=2", "LARK-06"),
            MICA: ("synthetic-manual-mica#page=3",),
        }
        reply = json.dumps(
            {
                "status": "answered",
                "reason_code": "supported",
                "claims": [
                    {
                        "text": "X17 means the saved destination address differs from the current printer address."
                        if x17
                        else "N24 means discovery is disabled on this printer.",
                        "evidence_ids": ["CITE-1"],
                    },
                    *(
                        [
                            {
                                "text": "Recorded outcome: A one-page job reached the printer after the destination was corrected.",
                                "evidence_ids": ["CITE-2"],
                            }
                        ]
                        if x17
                        else []
                    ),
                ],
            }
        )
        result = None

        def retrieve(_: str, selected: str | None) -> SearchResult:
            nonlocal result
            keys = passages[LARK] if x17 and selected == LARK else (passages[MICA] if n24 else ())
            hits = [
                Hit(rank=rank, cosine_similarity=0, chunk=chunks[key])
                for rank, key in enumerate(keys, 1)
            ]
            result = SearchResult(
                run_id="fixture",
                status="ok" if hits else "no_results",
                index_fingerprint="fixture",
                device="fixture",
                duration_ms=0,
                mode=mode,
                model_id=selected,
                hits=hits,
            )
            return result

        response = answer_question(
            question,
            model,
            retrieve=retrieve,
            generator=FixtureGenerator(reply),
            sources=sources,
            models=models,
            code_models={"X17": set(models)},
            corpus_fingerprint="fixture",
            index_fingerprint="fixture",
            retrieval_mode=mode,
        )
        return response, result

    return answer


def result_card(state: str, title: str, message: str = "", body: str = "") -> str:
    return (
        '<section class="result-card" aria-labelledby="result-heading">'
        f'<div class="result-status {escape(state)}" role="status" aria-atomic="true">'
        f'<h2 id="result-heading" tabindex="-1">{escape(title)}</h2>'
        + (f"<p>{escape(message)}</p>" if message else "")
        + f"</div>{body}</section>"
    )


EMPTY = result_card(
    "idle",
    "Answer & evidence",
    "Look up a question to see its answer and supporting passages.",
    '<dl class="source-guide">'
    "<div><dt>Printer manuals</dt><dd>Citations show the physical page.</dd></div>"
    "<div><dt>Service tickets</dt><dd>Citations show the ticket ID.</dd></div>"
    "</dl>",
)
WORKING = result_card(
    "working", "Looking up documentation", "The answer will appear after its citations are checked."
)


def render_answer(
    answer: Answer,
    result: SearchResult | None,
    sources: dict[str, Source],
    *,
    fixture: bool,
    note: str = "",
) -> str:
    """Return the escaped result card. The caller supplies `note` as trusted HTML."""
    hits = result.hits if result else []
    chunks = {hit.chunk.chunk_id: hit.chunk for hit in hits}
    body = [note]
    cited = {}
    for claim in answer.claims:
        ids = " ".join(
            f'<span class="citation-id">{escape(citation.evidence_id)}</span>'
            for citation in claim.citations
        )
        body.append(f'<p class="claim">{escape(unescape(claim.text))} {ids}</p>')
        cited.update((citation.evidence_id, citation) for citation in claim.citations)
    if cited:
        body.append('<h3 class="evidence-heading">Supporting evidence</h3>')
        for citation in cited.values():
            chunk = chunks[citation.chunk_id]
            source = sources[chunk.source_id]
            if answer.trace.context_citations.get(
                citation.evidence_id
            ) != chunk.chunk_id or citation != cite(citation.evidence_id, chunk, source):
                raise ValueError("citation metadata disagrees with approved evidence")
            if not source.redistribution_allowed:
                chunk = chunk.model_copy(
                    update={"text": "Passage reproduction is restricted. Use the source page."}
                )
            kind = (
                "Fictional ticket"
                if citation.ticket_id
                else ("Synthetic document" if citation.synthetic else "Approved manual")
            )
            body.append(
                f'<div class="evidence"><span class="source-kind">{kind}</span>'
                f"{evidence_details(citation, chunk)}</div>"
            )
    if not fixture and hits:
        ranks = "".join(
            f"<li>{escape(hit.chunk.evidence_key)}</li>"
            for hit in sorted(hits, key=lambda hit: hit.rank)
        )
        body.append(
            f'<details class="run-detail"><summary>Ranked evidence</summary><ol>{ranks}</ol></details>'
        )
    if not fixture and answer.trace.durations_ms:
        timings = "".join(
            f"<li>{escape(stage.title())} <strong>{ms:,.1f} ms</strong></li>"
            for stage, ms in answer.trace.durations_ms.items()
        )
        body.append(
            f'<details class="run-detail"><summary>Stage timings</summary><ul>{timings}</ul></details>'
        )

    if answer.status == "answered":
        return result_card("answered", "Answered", body="".join(body))
    if answer.status == "insufficient_evidence":
        clarification = answer.clarifying_question is not None
        title = "Clarification needed" if clarification else "Insufficient evidence"
        message = (
            answer.clarifying_question or answer.message or "The sources did not support an answer."
        )
        return result_card(
            "clarify" if clarification else "abstained", title, unescape(message), "".join(body)
        )
    if answer.trace.error_class == "TimeoutError":
        title, message = "Lookup timed out", "Try again after the current request finishes."
    elif answer.trace.prevalidation_invalid:
        title, message = (
            "Answer withheld",
            "The generated reply failed the answer or citation check.",
        )
    elif answer.reason_code == "input_token_limit":
        title, message = "Question exceeds the token limit", "Shorten the question and try again."
    else:
        title, message = "Lookup failed", "The pipeline encountered an error. Try again."
    return result_card("error", title, message, "".join(body))


def recorded_examples(
    root: Path, sources: dict[str, Source]
) -> list[tuple[str, str, str | None, str]]:
    """Render the Phase 10 live outcomes as (label, question, model, card), without a backend."""
    # Outcomes are transcribed from the 2026-12-23 live run in tasks/phase-10.md. The capture kept
    # only the cited passage, which is rebuilt here from the checksummed manual.
    source = sources["synthetic-manual-lark"]
    (chunk,) = evidence_chunks(root, source, load_config(root), {"synthetic-manual-lark#page=2"})
    citation = cite("CITE-4", chunk, source)
    result = evidence_result("recorded", [chunk])
    trace = AnswerTrace(device="recorded", context_citations={"CITE-4": chunk.chunk_id})
    records = (
        (
            "Cited X17 answer",
            QUESTION,
            LARK,
            "20:43",
            {
                "status": "answered",
                "claims": [
                    DisplayClaim(
                        text="X17 means the saved destination address differs from the current printer address.",
                        citations=[citation],
                    )
                ],
            },
        ),
        (
            "Shared X17 code",
            QUESTION,
            None,
            "20:44",
            {
                "status": "insufficient_evidence",
                "clarifying_question": "Which printer model is this for?",
            },
        ),
        (
            "Undocumented tray depth",
            MISSING,
            LARK,
            "20:44",
            {
                "status": "insufficient_evidence",
                "message": "The cited passages did not directly support the generated answer.",
            },
        ),
    )
    examples = []
    for label, question, model, time, outcome in records:
        answer = Answer(reason_code="recorded", trace=trace, **outcome)
        source_note = f" Source revision {escape(citation.revision)}." if answer.claims else ""
        note = (
            '<p class="recorded-note"><strong>Recorded result.</strong> '
            f"“{escape(question)}” with printer model {'Lark 220' if model else 'unspecified'}. "
            f"Saved from the live demo on December 23, 2026 at {time} UTC, revision "
            f'<a href="{RECORDED_COMMIT}" target="_blank" rel="noopener noreferrer">'
            f"{RECORDED_REVISION[:7]}</a>.{source_note}</p>"
        )
        # fixture=True omits ranks and timings, which these records do not carry.
        card = render_answer(answer, result, sources, fixture=True, note=note)
        examples.append((label, question, model, card))
    return examples


class UIService:
    def __init__(self, root: Path, answer: AnswerCall, *, fixture: bool) -> None:
        self.root = root
        self.answer = answer
        self.fixture = fixture
        self.sources = {
            source.source_id: source for source in load_sources(root, load_config(root))
        }
        self.models = approved_models(self.sources.values())

    def lookup(self, question: str, model: str | None, mode: RetrievalMode) -> str:
        if not isinstance(question, str) or len(question) > MAX_QUESTION or not question.strip():
            return result_card(
                "error",
                "Check the question",
                f"Enter a printer question up to {MAX_QUESTION} characters.",
            )
        if model is not None and (not isinstance(model, str) or model not in self.models):
            return result_card(
                "error",
                "Check the printer model",
                "Choose a model from the list or leave it unspecified.",
            )
        if mode not in RETRIEVAL_MODES:
            return result_card(
                "error", "Check the retrieval strategy", "Select one of the listed strategies."
            )
        try:
            result, search = self.answer(" ".join(question.split()), model, mode)
            return render_answer(result, search, self.sources, fixture=self.fixture)
        except FixtureUnavailable:
            return result_card(
                "idle",
                "Example unavailable",
                "This fixture preview only handles the listed examples and sample label.",
            )
        except RuntimeUnavailable:
            return result_card(
                "error",
                "Hosted runtime unavailable",
                "Use the fixture preview or run the private notebook on eligible compute.",
            )
        except TimeoutError:
            return result_card(
                "error", "Lookup timed out", "Try again after the current request finishes."
            )
        except Exception:
            # Keep exception values and tracebacks out of the UI and request logs.
            return result_card(
                "error", "Lookup failed", "The pipeline encountered an unexpected error. Try again."
            )

    def read_image(self, payload: str) -> tuple[str, str | None, str]:
        if payload == "too-large":
            return "Choose a PNG or JPEG no larger than 5 MiB.", None, ""
        try:
            if payload == "sample" and self.fixture:
                image = self.root / SAMPLE_IMAGE
                raw, name = image.read_bytes(), image.name
            else:
                name, sep, encoded = payload.partition(":")
                if (
                    not sep
                    or name not in {"png", "jpg", "jpeg"}
                    or len(encoded) > MAX_IMAGE_PAYLOAD
                ):
                    raise ImageInputError("Choose a PNG or JPEG no larger than 5 MiB.")
                raw, name = b64decode(encoded, validate=True), f"label.{name}"
            if self.fixture and sha256(raw).hexdigest() != SAMPLE_DIGEST:
                return "Fixture preview supports only the built-in Mica sample image.", None, ""
            ocr = fixture_ocr if self.fixture else tesseract_ocr
            read = extract_image(raw, name, self.models, ocr)
            model_status = read.model.status.replace("_", " ")
            code_status = read.code.status.replace("_", " ")
            return (
                f"Model {model_status}. Code {code_status}. Review both fields before searching.",
                read.model.value,
                read.code.value or "",
            )
        except Base64Error:
            return "Image data could not be read. Choose a fresh PNG or JPEG.", None, ""
        except ImageInputError as exc:
            return str(exc), None, ""
        except Exception:
            return "Image reader unavailable. Type the model and error code to continue.", None, ""

    def lookup_code(self, model: str | None, code: str, mode: RetrievalMode) -> str:
        if (
            not isinstance(code, str)
            or len(code) > 16
            or not isinstance(model, str)
            or model not in self.models
        ):
            return result_card(
                "error",
                "Check the image fields",
                "Choose the printer model and enter one error code.",
            )
        try:
            question, selected = confirmed_query(model, code, self.models, confirmed=True)
        except ImageInputError:
            return result_card(
                "error", "Check the image fields", "Enter one error code as printed, such as X17."
            )
        return self.lookup(question, selected, mode)


def fixture_ocr(_: bytes) -> list[OCRWord]:
    return [
        OCRWord(value, 100, (1, 1, 1, line))
        for line, values in enumerate((("MICA", "410"), ("CODE", "N24")), 1)
        for value in values
    ]
