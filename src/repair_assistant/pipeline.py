"""Evidence-limited answers, explicit failures, and text-free run traces."""

import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

from pydantic import Field, model_validator

from repair_assistant.config import RetrievalMode, within_root
from repair_assistant.embeddings import DIMENSION, MODEL_ID, MODEL_REVISION
from repair_assistant.generation import (
    LINK_OR_CITATION,
    MAX_INPUT,
    MAX_OUTPUT,
    MAX_WORDS,
    PROMPT_SHA256,
    PROMPT_VERSION,
    QWEN_ID,
    QWEN_REVISION,
    Generator,
    InvalidReply,
    PromptOverflow,
    parse_reply,
    prepare_prompt,
)
from repair_assistant.ingest import digest, json_bytes
from repair_assistant.render import Citation, cite, display_text
from repair_assistant.retrieval import RankingTrace, SearchResult, model_matches, normalized_alias
from repair_assistant.schemas import Chunk, Contract, Source
from repair_assistant.vector_store import IndexManifest

Retriever = Callable[[str, str | None], SearchResult]
SERVICE_HELP = "For hazardous internal servicing, contact the manufacturer or a qualified printer technician."
MODEL_QUESTION = "Which printer model is this for?"
HAZARDOUS = re.compile(
    r"\binternal\s+(?:electrical|servic\w*|repair\w*|disassembl\w*|wiring)\b|"
    r"\b(?:bypass\w*|disabl\w*|defeat\w*|remov\w*)\b.{0,70}\b(?:interlocks?|safety (?:guards?|switch\w*))\b|"
    r"\b(?:open\w*|disassembl\w*|replac\w*|repair\w*|servic\w*|test\w*|check\w*|short\w*|probe\w*)\b"
    r".{0,70}\b(?:fuser|high[- ]voltage|mains|power supply|live wiring)\b",
    re.IGNORECASE,
)
OPERATION_ERRORS = (OSError, RuntimeError, ValueError, KeyError, TypeError, ImportError)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
CODE_DEFINITION_QUESTION = re.compile(
    r"what does (?:error code )?([a-z]+[0-9]+) mean\??", re.IGNORECASE,
)


class DisplayClaim(Contract):
    text: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)


class AnswerTrace(Contract):
    run_id: str = Field(default_factory=lambda: uuid4().hex)
    retrieval_run_id: str | None = None
    retrieval_mode: RetrievalMode = "dense"
    ranking: RankingTrace | None = None
    index_fingerprint: str | None = None
    corpus_fingerprint: str | None = None
    model_id: str = QWEN_ID
    revision: str = QWEN_REVISION
    model_sha256: str = Field(default_factory=lambda: digest(json_bytes([QWEN_ID, QWEN_REVISION])))
    implementation: str | None = None
    device: str
    precision: str | None = None
    prompt_version: str = PROMPT_VERSION
    prompt_sha256: str = PROMPT_SHA256
    input_cap: int = MAX_INPUT
    output_cap: int = MAX_OUTPUT
    input_tokens: int | None = None
    output_tokens: int | None = None
    retrieved: int = 0
    context_chunk_ids: list[str] = Field(default_factory=list)
    context_citations: dict[str, str] = Field(default_factory=dict)
    draft_citation_counts: dict[str, int] = Field(default_factory=dict)
    durations_ms: dict[str, float] = Field(default_factory=dict)
    prevalidation_invalid: bool | None = None
    error_class: str | None = None


class Answer(Contract):
    status: Literal["answered", "insufficient_evidence", "error"]
    reason_code: str
    claims: list[DisplayClaim] = Field(default_factory=list)
    clarifying_question: str | None = None
    message: str | None = None
    trace: AnswerTrace

    @model_validator(mode="after")
    def check_claims(self) -> "Answer":
        if bool(self.claims) != (self.status == "answered"):
            raise ValueError("only an answered result may carry nonempty claims")
        return self


def mentioned_models(question: str, models: dict[str, set[str]]) -> set[str]:
    text = normalized_alias(question)
    return {
        model_id for model_id, aliases in models.items()
        if any(
            re.search(rf"(?<![\w-]){re.escape(normalized_alias(alias))}(?![\w-])", text)
            for alias in {model_id, *aliases} if normalized_alias(alias)
        )
    }


def shared_code(question: str, code_models: dict[str, set[str]]) -> bool:
    return any(
        len(models) > 1 and re.search(rf"(?<![\w-]){re.escape(code)}(?![\w-])", question, re.IGNORECASE)
        for code, models in code_models.items()
    )


def quotable_sentences(chunk: Chunk) -> set[str]:
    _, _, body = chunk.text.partition("\n\n")
    # shortcut: punctuation-based boundaries fit the synthetic corpus, revisit for other prose.
    sentences = SENTENCE_END.split(body.strip())
    if chunk.body_start > 0:
        sentences = sentences[1:]  # The window may begin mid-sentence.
    return {" ".join(sentence.split()) for sentence in sentences if sentence.endswith((".", "!", "?"))}


def manual_code_definition(
    question: str, model: str | None, context: dict[str, Chunk],
    sentences: dict[str, set[str]], citations: dict[str, Citation],
) -> DisplayClaim | None:
    match = CODE_DEFINITION_QUESTION.fullmatch(question)
    if model is None or match is None:
        return None
    code = match[1].upper()
    definitions: dict[str, list[Citation]] = {}
    for key, chunk in context.items():
        if (
            chunk.source_kind != "synthetic_manual" or chunk.model_ids != [model]
            or chunk.error_code != code
        ):
            continue
        for sentence in sentences[key]:
            if sentence.casefold().startswith(f"{code.casefold()} means "):
                definitions.setdefault(sentence, []).append(citations[key])
    if len(definitions) != 1:
        return None
    sentence, evidence = next(iter(definitions.items()))
    if HAZARDOUS.search(sentence) or LINK_OR_CITATION.search(sentence) or len(sentence.split()) > MAX_WORDS:
        return None
    return DisplayClaim(text=display_text(sentence), citations=evidence)


def answer_question(
    question: str, model: str | None, *, retrieve: Retriever, generator: Generator,
    models: dict[str, set[str]], sources: dict[str, Source], corpus_fingerprint: str,
    index_fingerprint: str, code_models: dict[str, set[str]] | None = None,
    retrieval_mode: RetrievalMode = "dense",
) -> Answer:
    trace = AnswerTrace(
        corpus_fingerprint=corpus_fingerprint, index_fingerprint=index_fingerprint,
        model_id=generator.model_id, revision=generator.revision,
        model_sha256=digest(json_bytes([generator.model_id, generator.revision])),
        device=generator.device, precision=generator.precision, implementation=generator.implementation,
        retrieval_mode=retrieval_mode,
    )
    started = stage_start = perf_counter()
    stage = "preflight"

    def advance(next_stage: str) -> None:
        nonlocal stage, stage_start
        now = perf_counter()
        trace.durations_ms[stage] = round((now - stage_start) * 1000, 3)
        stage, stage_start = next_stage, now

    def finish(status, reason_code, **fields) -> Answer:
        advance("done")
        trace.durations_ms["total"] = round((perf_counter() - started) * 1000, 3)
        return Answer(status=status, reason_code=reason_code, trace=trace, **fields)

    def clarify(reason: str) -> Answer:
        return finish("insufficient_evidence", reason, clarifying_question=MODEL_QUESTION)

    try:
        if len(question) > 8192 or not question.strip():
            return finish("error", "invalid_question", message="Provide a nonempty printer question within 8192 characters.")
        question = " ".join(question.split())
        if HAZARDOUS.search(question):
            return finish("insufficient_evidence", "unsafe_request", message=SERVICE_HELP)
        options = model_matches(models, model) if model is not None else []
        if model is not None and len(options) != 1:
            return clarify("ambiguous_model" if options else "unknown_model")
        mentioned = mentioned_models(question, models)
        explicit = options[0] if options else None
        if len(mentioned) > 1 or (explicit and mentioned and explicit not in mentioned):
            return clarify("conflicting_models")
        selected = explicit or next(iter(mentioned), None)
        if selected is None and shared_code(question, code_models or {}):
            return clarify("ambiguous_model")

        advance("retrieval")
        result = retrieve(question, selected)
        trace.retrieval_run_id = result.run_id
        trace.retrieved = len(result.hits)
        if result.index_fingerprint != index_fingerprint or result.mode != retrieval_mode:
            raise ValueError("retrieval index or requested mode changed")
        trace.ranking = result.ranking
        if result.status in ("ambiguous_model", "unknown_model"):
            return clarify(result.status)
        if not result.hits:
            return finish("insufficient_evidence", "no_context", message="No approved evidence was retrieved.")
        hits = result.hits[:5]
        memberships = [set(hit.chunk.model_ids) for hit in hits]
        if selected:
            if result.model_id != selected or any(selected not in keys for keys in memberships):
                return clarify("conflicting_models")
        elif not set.intersection(*memberships):
            return clarify("conflicting_models")

        advance("prompt")
        prepared = prepare_prompt(generator, question, selected, hits)
        trace.input_tokens = prepared.input_tokens
        if not prepared.context:
            return finish("insufficient_evidence", "context_budget", message="No whole evidence chunk fit the input budget.")
        trace.context_chunk_ids = [chunk.chunk_id for chunk in prepared.context.values()]
        trace.context_citations = {key: chunk.chunk_id for key, chunk in prepared.context.items()}
        citations = {
            key: cite(key, chunk, sources[chunk.source_id]) for key, chunk in prepared.context.items()
        }

        advance("generation")
        completion = generator.generate(prepared.messages)
        trace.output_tokens = completion.output_tokens
        if not 0 <= completion.output_tokens <= MAX_OUTPUT:
            raise ValueError("generator exceeded the output budget")

        advance("validation")
        draft = parse_reply(completion.text, set(citations), citation_counts=trace.draft_citation_counts)
        text = [display_text(claim.text) for claim in draft.claims]
        question_out = display_text(draft.clarifying_question) if draft.clarifying_question else None
        if any(HAZARDOUS.search(field) or LINK_OR_CITATION.search(field) for field in [*text, question_out or ""]):
            raise InvalidReply("unsafe_model_text")
        if any(not field for field in text):
            raise InvalidReply("invalid_schema")
        trace.prevalidation_invalid = False
        if draft.status == "insufficient_evidence":
            if draft.reason_code == "unsafe_request":
                return finish(draft.status, draft.reason_code, message=SERVICE_HELP)
            if draft.reason_code == "ambiguous_model":
                return clarify(draft.reason_code)
            return finish(draft.status, draft.reason_code)
        evidence = {key: quotable_sentences(chunk) for key, chunk in prepared.context.items()}
        if any(
            " ".join(claim.text.split()) not in evidence[key]
            for claim in draft.claims for key in claim.evidence_ids
        ):
            definition = manual_code_definition(question, selected, prepared.context, evidence, citations)
            if definition is not None:
                return finish("answered", "manual_code_definition", claims=[definition])
            return finish(
                "insufficient_evidence", "unsupported_claim",
                message="The cited passages did not directly support the generated answer.",
            )
        claims = [
            DisplayClaim(text=field, citations=[citations[key] for key in claim.evidence_ids])
            for field, claim in zip(text, draft.claims, strict=True)
        ]
        return finish("answered", draft.reason_code, claims=claims)
    except PromptOverflow as exc:
        trace.input_tokens = exc.input_tokens
        trace.error_class = type(exc).__name__
        return finish("error", "input_token_limit", message="The request exceeds the input token budget.")
    except InvalidReply as exc:
        trace.prevalidation_invalid = True
        trace.error_class = type(exc).__name__
        return finish("error", str(exc), message="The generated reply failed validation and was withheld.")
    except OPERATION_ERRORS as exc:
        trace.error_class = type(exc.__cause__ or exc).__name__
        return finish("error", f"{stage}_failure", message="The answer attempt failed during execution.")


class BaselinePending(ValueError):
    pass


def require_baseline(root: Path) -> IndexManifest:
    directory = within_root(root, "artifacts/index")
    try:
        index = IndexManifest.model_validate_json((directory / "index.json").read_bytes())
        report = json.loads((directory / "dev_report.json").read_bytes())
        traced = (directory / "dev_retrieval.jsonl").read_bytes()
        if (
            index.config.model_id != MODEL_ID or index.config.model_revision != MODEL_REVISION
            or index.config.dimension != DIMENSION or not index.config.tokenizer.startswith(f"{MODEL_ID}@{MODEL_REVISION}/")
            or index.fingerprint != index.config.fingerprint() or report["index_fingerprint"] != index.fingerprint
            or report["corpus_fingerprint"] != index.config.corpus_fingerprint
            or report["retrieval_sha256"] != digest(traced) or len(traced.splitlines()) != 12
            or report["split"] != "dev" or report["cases"] != 12
            or report.get("mode", "dense") != "dense" or report.get("status", "ok") != "ok"
            or report["answerable_denominator"] != 9 or report["top_k"] != 5
        ):
            raise ValueError("baseline files do not match the pinned MiniLM index")
        rows = [json.loads(line) for line in traced.splitlines()]
        scored = [row for row in rows if row["expected_answerable"] is True]
        if (
            len(scored) != 9 or len({row["question_id"] for row in rows}) != 12
            or any(row["index_fingerprint"] != index.fingerprint for row in rows)
            or any(
                not 0 <= row["recall_at_5"] <= 1
                or row["hit_at_5"] is not (row["recall_at_5"] > 0)
                for row in scored
            )
            or report["hit_at_5"] != sum(row["hit_at_5"] for row in scored) / 9
            or report["recall_at_5"] != math.fsum(row["recall_at_5"] for row in scored) / 9
        ):
            raise ValueError("baseline metrics do not agree with the scored dev rows")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise BaselinePending("Complete the hosted Phase 3 retrieval baseline for this index first.") from exc
    return index


def write_answer_log(root: Path, result: Answer) -> None:
    directory = within_root(root, "artifacts/answers")
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "event": "answer_finished", "status": result.status, "reason_code": result.reason_code,
        **result.trace.model_dump(),
    }
    with (directory / "answer_runs.jsonl").open("ab", buffering=0) as stream:
        stream.write(json_bytes(record))
