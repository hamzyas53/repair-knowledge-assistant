# Retrieval architecture and dev comparison

## Notebook request flow

The Kaggle notebook installs the measured CPU lock in an isolated virtual environment. One local child process in the hosted notebook builds and reopens embedded Chroma, then reuses its encoder, generator and reranker for later queries. The notebook sends a question, optional model and mode to the same search and answer functions used by the benchmark. The renderer escapes answer text and source excerpts and expands checked citations and ranked passages inline. The trace distinguishes clarification, abstention, validation errors and runtime errors. The first request includes setup and can load model weights. [Canonical notebook](../notebooks/demo.ipynb)

All three modes start with the same verified Phase 2 corpus and Phase 3 Chroma index. Canonical model IDs and exact aliases determine which records Chroma can return. A candidate that disagrees with the selected model causes an error. Each mode supplies up to five chunks to the same Phase 4 prompt and context selector. Source locators, the 2,048-token input cap, the Qwen revision and the safety checks stay the same. [Conceptual hybrid retrieval reference](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/rag_tutorials/local_hybrid_search_rag)

| Mode | Candidate generation | Final ranking |
| --- | --- | --- |
| `dense` | Exact cosine ranks over the selected Chroma pool | First five cosine ranks |
| `hybrid` | First 15 dense and first 15 BM25 ranks | First five from the 20 highest fused IDs |
| `hybrid_rerank` | Same fused pool of at most 20 IDs | Cross-encoder ranks the query/chunk pairs and returns the first five |

Dense remains the default. The standalone dense search retains the previous diagnostic `--top-k` option. Both hybrid modes use a fixed five-hit limit. An empty or small filtered pool returns fewer hits. All score ties break by ascending chunk ID.

## Proposed API-backed deployment

Phase 11 uses the existing BM25 implementation to stage keyword rankings over approved synthetic passages with exact printer-model and error-code filtering. The Supabase Edge Function resolves an approved example ID and sends that preset question and its selected passages to Liquid LFM3-1.7B Free through OpenRouter. The response preserves supported claims, clarification, insufficient evidence, and lookup failure as distinct outcomes. Each displayed claim must match a complete sentence in every passage it cites, and each citation retains its approved source and page or ticket ID. [Phase 11 contract](../tasks/phase-11.md#contract)

The current Python retrieval and validation behavior is the reference for compatibility tests. A later dense retrieval option could use Supabase pgvector and an embedding model shared by the indexed passages and incoming questions. Reevaluate retrieval and grounding when changing the search method or model. [Supabase pgvector](https://supabase.com/docs/guides/database/extensions/pgvector) · [Proposed deployment](deployment.md#openrouter-and-supabase-plan)

## Lexical ranking, fusion and reranking

BM25Okapi uses the same deterministic tokenizer for the query and the filtered chunk text plus its declared model aliases. It case-folds English text and normalizes common dash variants before splitting. It keeps internal hyphens, periods, slashes and underscores in alphanumeric tokens. `E17` and `E170` therefore remain distinct, as do `FIC-LARK-220` and `FIC-LARK-2200`. Multiword aliases such as `Lark 220` use two tokens and retain full-phrase matching in the metadata filter. The lexical branch discards documents with no shared terms. A genuine match can have a zero or negative BM25 score in a small corpus. The vocabulary comes only from verified chunks and their aliases. The small filtered BM25 pool is rebuilt in memory per query, so its build time is included in the lexical stage measurement. [rank-bm25 package](https://pypi.org/project/rank-bm25/0.2.2/)

Fusion sums `1 / (60 + rank)` once for each list in which the chunk appears, with rank starting at 1. A chunk listed in both channels occupies one slot. The three scores represent cosine alignment, lexical relevance and cross-encoder ranking. Fusion uses ranks so these scales never need to be compared. None of these ranking scores is a probability.

The hosted adapter pins `cross-encoder/ms-marco-MiniLM-L6-v2` at `233902d25c440f23af6f7d6e94d2946bac0bee0a`, requires SafeTensors, disables remote model code and uses batches of eight. It checks the actual tokenizer length for each question/chunk pair, including special tokens, against 512 before prediction. An oversized pair, model failure, or invalid score is explicit. Retrieval does not substitute a different mode. [Pinned cross-encoder files](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a), [SentenceTransformers CrossEncoder API](https://sbert.net/docs/package_reference/cross_encoder/model.html)

## Run in the hosted dev notebook

Complete the [Phase 3 retrieval baseline](hosted_retrieval.md) in an eligible free notebook. Use the same verified MiniLM index and its dev report and traced rows. Copy the Phase 5 project source into the hosted workspace and use the dev-only export prepared in Phase 3. The comparison verifies that the dev question hash matches the measured dense baseline. Keep the test split outside the notebook during comparison. The adapter targets the Phase 3 SentenceTransformers interface. The cell below installs the declared BM25 dependency into that environment. CPU is an option if the notebook permits the required time and memory.

```python
import json
import subprocess
from pathlib import Path

root = Path.cwd()
python = str(root / ".venv/bin/python")
cli = [python, "-m", "repair_assistant.cli"]
device = "cpu"
subprocess.run([python, "-m", "pip", "install", "-e", "."], cwd=root, check=True)
subprocess.run([python, "-m", "pip", "check"], cwd=root, check=True)

subprocess.run([*cli, "compare-retrieval", "--hosted", "--device", device], cwd=root, check=True)
comparison = json.loads((root / "artifacts/dev_comparison.json").read_bytes())
run_dir = root / comparison["freeze_path"]

# Separate, unscored model-filter smoke using a dev issue family.
smoke = subprocess.check_output([
    *cli, "search", "Why does the preview look like Letter after I loaded longer paper?", "--model", "Lark 220",
    "--mode", "hybrid_rerank", "--hosted", "--device", device,
], cwd=root)
result = json.loads(smoke)
assert result["status"] == "ok" and result["hits"]
assert all("FIC-LARK-220" in hit["chunk"]["model_ids"] for hit in result["hits"])
(run_dir.parent / "retrieval_smoke.json").write_bytes(smoke)
(run_dir.parent / "requirements-ml.lock").write_bytes(subprocess.check_output(
    [python, "-m", "pip", "freeze", "--exclude-editable"], cwd=root,
))
```

The dev report uses nine answerable cases for Hit@5 and Recall@5 and lists the three other dev cases descriptively. It records the paraphrase IDs and retrieved evidence keys, missing hits, model filter failures and per-mode query and stage timings. The mean latency delta is measured against dense. The reranking time includes first-use model loading, so review the first query and later query timings separately. The current dev split has no exact-code category. Inspect the separate model-filter smoke against the cited Lark guide or ticket and keep it outside the dev scores. Reserve the X17 exact-code check for post-freeze evaluation. The comparison writes an explicit failed status if a filter or reranker fails.

Keep `artifacts/dev_comparison.json`, the three per-query JSONL files, the smoke result and the hosted dependency lock in the saved run. A successful comparison writes `freeze.json` with the corpus and index fingerprints, fixed settings, dev hash, MiniLM and cross-encoder revisions, Qwen revision and prompt hash. Review the dev results and keep that freeze before any holdout evaluation. The requested preset parameters were chosen before scoring, so there were no dev-tuned changes.
