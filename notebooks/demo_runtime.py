"""Run a notebook's model session in its isolated Kaggle Python environment."""

import json
import sys
from contextlib import redirect_stdout
from html import escape, unescape
from pathlib import Path
from time import perf_counter

from repair_assistant.config import RetrievalMode, load_config
from repair_assistant.embeddings import MiniLMEncoder
from repair_assistant.generation import Generator, QwenGenerator
from repair_assistant.ingest import build_corpus, load_sources
from repair_assistant.pipeline import OPERATION_ERRORS, Answer, answer_question
from repair_assistant.render import cite, evidence_details
from repair_assistant.rerank import CrossEncoderReranker
from repair_assistant.retrieval import SearchResult, search
from repair_assistant.schemas import Chunk
from repair_assistant.vector_store import build_index, open_index

STRATEGIES = {
    "dense": "MiniLM cosine ranking",
    "hybrid": "MiniLM and BM25 with reciprocal rank fusion",
    "hybrid_rerank": "Hybrid candidates reordered by the cross-encoder",
}


def answer_html(answer: Answer, chunks: dict[str, Chunk]) -> str:
    label = {
        "answered": "Answered",
        "insufficient_evidence": "Clarification needed"
        if answer.clarifying_question
        else "Abstained",
        "error": "Answer error",
    }[answer.status]
    fields = (answer.message, answer.clarifying_question)
    content = [f"<h3>{label}</h3><p><code>{escape(answer.reason_code)}</code></p>"]
    content.extend(f"<p>{escape(unescape(field))}</p>" for field in fields if field)
    for claim in answer.claims:
        content.append(f"<p>{escape(unescape(claim.text))}</p>")
        content.extend(
            evidence_details(citation, chunks[citation.chunk_id]) for citation in claim.citations
        )
    timings = " · ".join(
        f"{escape(stage)} {ms:,.1f} ms" for stage, ms in answer.trace.durations_ms.items()
    )
    if timings:
        content.append(f"<p><small>Measured answer timing · {timings}</small></p>")
    return "\n".join(content)


class DemoSession:
    def __init__(self, root: Path, *, generator: Generator | None = None) -> None:
        self.sources = {
            source.source_id: source
            for source in load_sources(root, load_config(root))
            if source.status == "approved"
        }
        self.encoder = MiniLMEncoder("cpu")
        if not (root / "artifacts/corpus/manifest.json").is_file():
            build_corpus(root, self.encoder.tokenizer)
        build_index(root, self.encoder)
        self.index = open_index(root, self.encoder)
        self.generator = QwenGenerator("cpu") if generator is None else generator
        self.reranker = CrossEncoderReranker("cpu")

    def answer(
        self, question: str, model: str | None, mode: RetrievalMode,
    ) -> tuple[Answer, SearchResult | None]:
        result: SearchResult | None = None

        def retrieve(text: str, selected: str | None) -> SearchResult:
            nonlocal result
            result = search(
                self.index,
                self.encoder,
                text,
                selected,
                mode=mode,
                reranker=self.reranker if mode == "hybrid_rerank" else None,
            )
            return result

        answer = answer_question(
            question,
            model,
            retrieve=retrieve,
            generator=self.generator,
            models=self.index.models,
            sources=self.sources,
            corpus_fingerprint=self.index.manifest.config.corpus_fingerprint,
            index_fingerprint=self.index.manifest.fingerprint,
            code_models=self.index.code_models,
            retrieval_mode=mode,
        )
        return answer, result

    def query(self, question: str, model: str | None, mode: RetrievalMode) -> dict:
        answer, result = self.answer(question, model, mode)
        hits = result.hits if result else []
        content = [
            f"<h2>{escape(question[:300])}</h2>",
            f"<p>{STRATEGIES[mode]} · CPU</p>",
            answer_html(answer, {hit.chunk.chunk_id: hit.chunk for hit in hits}),
            "<h3>Retrieved sources</h3>",
        ]
        if result is not None:
            content.append(f"<p>Measured search time · {result.duration_ms:,.1f} ms</p>")
        if not hits:
            content.append("<p>No passages returned for this answer attempt.</p>")
        for hit in hits:
            chunk = hit.chunk
            citation = cite(f"Rank {hit.rank}", chunk, self.sources[chunk.source_id])
            content.append(evidence_details(citation, chunk))
        return {
            "status": answer.status,
            "reason": answer.reason_code,
            "mode": mode,
            "model": result.model_id if result else None,
            "retrieved": [hit.chunk.evidence_key for hit in hits],
            "timings_ms": answer.trace.durations_ms,
            "html": "\n".join(content),
        }


def main() -> int:
    root = Path.cwd()
    if (
        sys.platform != "linux"
        or not root.is_relative_to(Path("/kaggle/working"))
        or not Path("/kaggle/input").is_dir()
    ):
        print(
            json.dumps({"status": "error", "reason": "eligible_kaggle_runtime_required"}),
            flush=True,
        )
        return 1

    session = None
    try:
        from chromadb.errors import ChromaError
    except ImportError:
        print(json.dumps({"status": "error", "reason": "hosted_dependencies_missing"}), flush=True)
        return 1

    for line in sys.stdin:
        try:
            request = json.loads(line)
            mode = request["mode"]
            if mode not in STRATEGIES:
                raise ValueError("invalid retrieval mode")
            started = perf_counter()
            with redirect_stdout(sys.stderr):
                setup_ms = None
                if session is None:
                    session = DemoSession(root)
                    setup_ms = round((perf_counter() - started) * 1000, 1)
                response = session.query(request["question"], request["model"], mode)
                response["setup_ms"] = setup_ms
        except (*OPERATION_ERRORS, ChromaError) as exc:
            response = {
                "status": "error",
                "reason": "notebook_runtime_failure",
                "error_class": type(exc).__name__,
            }
        print(json.dumps(response), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
