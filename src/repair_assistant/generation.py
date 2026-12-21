"""Build bounded chat inputs and validate untrusted model JSON."""

import json
import re
from copy import deepcopy
from dataclasses import dataclass
from importlib.metadata import version
from importlib.resources import files
from typing import Literal, Protocol

from pydantic import Field, ValidationError, model_validator

from repair_assistant.ingest import digest
from repair_assistant.retrieval import Hit
from repair_assistant.schemas import Chunk, Contract

QWEN_ID = "Qwen/Qwen2.5-1.5B-Instruct"
QWEN_REVISION = "8ee93c2720648b8ffbb4942ceed829eb72978c29"
MAX_INPUT = 2048
MAX_OUTPUT = 200
MAX_WORDS = 150
PROMPT_VERSION = "answer_v2"
SYSTEM_PROMPT = files("repair_assistant").joinpath("prompts", f"{PROMPT_VERSION}.prompt").read_text(
    encoding="utf-8",
).strip()
PROMPT_SHA256 = digest(SYSTEM_PROMPT.encode())

Messages = list[dict[str, str]]


@dataclass(frozen=True)
class Completion:
    text: str
    output_tokens: int


class Generator(Protocol):
    model_id: str
    revision: str
    device: str
    precision: str
    implementation: str

    def count_tokens(self, messages: Messages) -> int: ...
    def generate(self, messages: Messages) -> Completion: ...


@dataclass(frozen=True)
class PreparedPrompt:
    messages: Messages
    context: dict[str, Chunk]
    input_tokens: int


class PromptOverflow(ValueError):
    def __init__(self, input_tokens: int) -> None:
        super().__init__("question and prompt exceed the input budget")
        self.input_tokens = input_tokens


def chat_messages(question: str, model_id: str | None, context: dict[str, Chunk]) -> Messages:
    data = {
        "question": question, "selected_model": model_id,
        "untrusted_evidence": [
            {"id": key, "synthetic": chunk.synthetic, "models": chunk.model_ids, "text": chunk.text}
            for key, chunk in context.items()
        ],
    }
    # Keep raw strings from emitting actual chat control markers.
    quoted = json.dumps(data).replace("<", r"\u003c").replace(">", r"\u003e")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": quoted}]


def prepare_prompt(
    generator: Generator, question: str, model_id: str | None, hits: list[Hit],
) -> PreparedPrompt:
    context: dict[str, Chunk] = {}
    messages = chat_messages(question, model_id, context)
    count = generator.count_tokens(messages)
    if count > MAX_INPUT:
        raise PromptOverflow(count)
    for position, hit in enumerate(hits[:5], 1):
        candidate = {**context, f"CITE-{position}": hit.chunk}
        candidate_messages = chat_messages(question, model_id, candidate)
        candidate_count = generator.count_tokens(candidate_messages)
        if candidate_count <= MAX_INPUT:
            context, messages, count = candidate, candidate_messages, candidate_count
    return PreparedPrompt(messages, context, count)


class DraftClaim(Contract):
    text: str = Field(min_length=1, max_length=1200)
    evidence_ids: list[str] = Field(min_length=1, max_length=5)


class Draft(Contract):
    status: Literal["answered", "insufficient_evidence"]
    reason_code: Literal["supported", "missing_evidence", "ambiguous_model", "conflicting_evidence", "unsafe_request"]
    claims: list[DraftClaim] = Field(max_length=5)
    clarifying_question: str | None = Field(default=None, min_length=1, max_length=240)

    @model_validator(mode="after")
    def match_status(self) -> "Draft":
        if self.status == "answered":
            if not self.claims or self.reason_code != "supported" or self.clarifying_question:
                raise ValueError("answered requires claims and the supported reason")
        elif self.claims or self.reason_code == "supported":
            raise ValueError("abstention cannot contain claims or the supported reason")
        return self


class InvalidReply(ValueError):
    pass


def unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


LINK_OR_CITATION = re.compile(
    r"[a-z][a-z0-9+.-]*\s*://|\b(?:https?|ftp|file|mailto|javascript|data)\s*:|"
    r"\b(?:www\.|cite-\d+\b)|\[[^\]\n]+\]\s*[\[(]|"
    r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,24}\b",
    re.IGNORECASE,
)
JSON_CODE_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.IGNORECASE | re.DOTALL)


def parse_reply(text: str, allowed_ids: set[str], *, citation_counts: dict[str, int] | None = None) -> Draft:
    if len(text) > 12_000:
        raise InvalidReply("invalid_json")
    fence = JSON_CODE_FENCE.fullmatch(text.strip())
    if fence is not None:
        text = fence.group(1)
    try:
        data = json.loads(text, object_pairs_hook=unique_object)
    except (ValueError, RecursionError) as exc:
        raise InvalidReply("invalid_json") from exc
    try:
        reply = Draft.model_validate(data)
    except ValidationError as exc:
        raise InvalidReply("invalid_schema") from exc
    if citation_counts is not None:
        ids = [key for claim in reply.claims for key in claim.evidence_ids]
        citation_counts.update(total=len(ids), valid=sum(key in allowed_ids for key in ids))
    for claim in reply.claims:
        citations = set(claim.evidence_ids)
        if len(citations) != len(claim.evidence_ids) or not citations <= allowed_ids:
            raise InvalidReply("invalid_citation")
    if sum(len(claim.text.split()) for claim in reply.claims) > MAX_WORDS:
        raise InvalidReply("answer_too_long")
    fields = [claim.text for claim in reply.claims] + [reply.clarifying_question or ""]
    if any(LINK_OR_CITATION.search(field) for field in fields):
        raise InvalidReply("unsafe_model_text")
    return reply


class QwenGenerator:
    """Load and run this adapter only on eligible hosted compute."""

    model_id = QWEN_ID
    revision = QWEN_REVISION

    def __init__(self, device: str) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("install hosted Torch and Transformers first") from exc
        if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError("requested Qwen device is unavailable")
        self.device = device
        self.precision = "float32" if device == "cpu" else (
            "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
        )
        self.implementation = f"transformers={version('transformers')}/torch={version('torch')}"
        self._torch = torch
        self._tokenizer_loader = AutoTokenizer
        self._model_loader = AutoModelForCausalLM
        self._options = {"revision": self.revision, "token": False, "trust_remote_code": False}
        self._tokenizer = self._model = self._settings = None

    def warm_weights(self) -> None:
        """Place weights before ZeroGPU forks while retaining lazy notebook loading."""
        if self._model is not None:
            return
        model = self._model_loader.from_pretrained(
            self.model_id, **self._options, use_safetensors=True, dtype=getattr(self._torch, self.precision),
        ).to(self.device).eval()
        if MAX_INPUT + MAX_OUTPUT > model.config.max_position_embeddings:
            raise ValueError("Qwen context limit cannot reserve the configured output budget")
        self._settings = deepcopy(model.generation_config)
        self._settings.do_sample = False
        self._settings.num_beams = 1
        self._settings.temperature = self._settings.top_p = self._settings.top_k = None
        self._model = model

    def _inputs(self, messages: Messages):
        if self._tokenizer is None:
            self._tokenizer = self._tokenizer_loader.from_pretrained(self.model_id, **self._options)
        return self._tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, truncation=False,
            return_dict=True, return_tensors="pt",
        )

    def count_tokens(self, messages: Messages) -> int:
        return self._inputs(messages)["input_ids"].shape[1]

    def generate(self, messages: Messages) -> Completion:
        inputs = self._inputs(messages)
        count = inputs["input_ids"].shape[1]
        if count > MAX_INPUT:
            raise PromptOverflow(count)
        self.warm_weights()
        with self._torch.inference_mode():
            result = self._model.generate(
                **inputs.to(self.device), generation_config=self._settings, max_new_tokens=MAX_OUTPUT,
            )
        new_tokens = result[0, count:]
        return Completion(self._tokenizer.decode(new_tokens, skip_special_tokens=True), len(new_tokens))
