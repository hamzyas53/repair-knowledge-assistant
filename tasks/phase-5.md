# Phase 5 checkpoint and Phase 6 handoff

**Phase 5 passes offline. Phase 6 measurement is blocked on hosted artifacts.** This checkout has no measured Phase 3 baseline or hosted index, Phase 4 citation review, or Phase 5 dev comparison and tested freeze. If those runs exist elsewhere, bring back their artifacts and verify them against the current hashes. No Phase 6 implementation or holdout scoring started during this handoff.

## Delivered

- `dense` retains exact cosine ranking and remains the default. `hybrid` fuses dense top 15 and BM25 top 15 by reciprocal rank with constant 60, deduplicates chunk IDs, and keeps up to 20 candidates. `hybrid_rerank` reranks that same pool before returning up to five hits.
- All modes use the same exact model resolution and Chroma metadata filter. The local BM25 tokenizer keeps whole, case-folded error codes and compound identifiers. BM25 excludes records with no shared term. Ranks use ascending chunk ID for ties.
- The cross-encoder is lazy and hosted-only in the CLI. Its pinned revision is `233902d25c440f23af6f7d6e94d2946bac0bee0a`. It requires SafeTensors, disables remote code, checks the pair tokenizer's 512-token cap without truncation, and scores batches of eight. Failures terminate reranking explicitly. The published SentenceTransformers 5.2.2 wheel was inspected to check the constructor, pair prediction arguments and configuration access. It was downloaded for source inspection into the ignored tool directory and was never installed locally. [Pinned cross-encoder files](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a)
- `search`, `eval-retrieval` and `answer` accept the same `--mode` values. Retrieval traces contain IDs, per-stage ranks, scores and timing. Phase 4's prompt, citation logic, safety checks and final context budget stay fixed. Comparison files are separate from the Phase 3 baseline files.

Phase 5 changed `src/repair_assistant/{config,retrieval,cli,pipeline}.py` and added `{lexical,rerank,comparison}.py`. It also changed `pyproject.toml`, `tests/test_retrieval.py`, `tests/test_pipeline.py` and `README.md`, and added `docs/architecture.md` and this checkpoint. This handoff only edits this file and `tasks/todo.md`. Git reports an unborn `main` with no staged changes or remotes. The project files are untracked, so reopen the same `D:\Resume Projects` folder in the fresh chat. The file list comes from the implementation record and current workspace because there is no committed diff.

## Reproduction and freeze

| Component | Fixed settings or observed fingerprint |
| --- | --- |
| Dense | Exact cosine on model-filtered Chroma records. `sentence-transformers/all-MiniLM-L6-v2` at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. 384 dimensions, normalized, 256-token encoder cap. |
| Hybrid | Dense top 15 and BM25 top 15, RRF constant 60, deduplicate by chunk ID, fused top 20. BM25 tokenizer `printer-identifiers-v1`. BM25Okapi `k1=1.5`, `b=0.75`, `epsilon=0.25`. |
| Hybrid rerank | Same fused top 20. `cross-encoder/ms-marco-MiniLM-L6-v2` at `233902d25c440f23af6f7d6e94d2946bac0bee0a`. Batch 8, pair cap 512 tokens including special tokens, no truncation. |
| Final context | All modes use the same model filter and up to 5 final chunks, with chunk ID as tie-break. The prompt admits whole chunks up to 2,048 input tokens and reserves 200 output tokens. Claims capped at 150 words. |
| Generator and frozen prompt | `Qwen/Qwen2.5-1.5B-Instruct` at `8ee93c2720648b8ffbb4942ceed829eb72978c29`, greedy. `answer_v1` system-prompt SHA-256 `8ee801d121744f611e144510d81f4ba76726fc0e278ba5c3dc9da1ddf4d26aa5`. |
| Frozen local corpus | 72 synthetic chunks. Corpus fingerprint `32aaf0678ba5b46c96439969397cd1ea7b073cb6b3853bc3b0e5dd3430bfe5e7`; chunk-file SHA-256 `40cf34f2866585c0847a85c340e859ea4d73b9a332dfb6e6db7ed617ad6e72ce`. The local counter is `offline-word-punctuation-v1`, with a 180-token cap and 30-token overlap. |
| Hosted corpus and index | No hosted fingerprint observed. Rebuild chunks with the pinned MiniLM tokenizer in the notebook, verify the cap and use the resulting corpus and index fingerprints in every benchmark mode. The local corpus fingerprint identifies the model-free build. |
| Frozen gold split | User-approved `data/evaluation/questions.jsonl` SHA-256 `12685dc2af448313fdaffa9fe69038bba60f089377a5ce777d086589deee256c`. Dev 12 (9 answerable, 3 unanswerable), holdout 36 (27 answerable, 9 unanswerable). All six data fingerprints verified. No holdout inference or tuning was observed. |

The code presets, source data and prompt are fixed. The measured retrieval freeze must bind the actual hosted index, corpus, dev hash and runtime to them. No candidate has won on measured dev results.

## Recorded local checks

Windows Python 3.11.9. Run from the project root:

| Command | Observed result |
| --- | --- |
| `.\.venv\Scripts\python.exe -m pip install 'rank-bm25==0.2.2'` | Installed rank-bm25 0.2.2 and NumPy 2.4.6. |
| `.\.venv\Scripts\python.exe -m pip install -e '.[dev]'` | Refreshed the editable install with the declared lexical dependency. |
| `.\.venv\Scripts\python.exe -m pip check` | No broken requirements found. |
| `.\.venv\Scripts\python.exe -m pytest` | 118 passed and 2 hosted integration tests skipped. Local tests use BM25 with fake dense vectors and a fake reranker. |
| `.\.venv\Scripts\python.exe -m ruff check .` | All checks passed. |
| `.\.venv\Scripts\python.exe -m repair_assistant.cli validate-data` | 60 tickets, 48 questions, 12 dev/36 test and all six freeze fingerprints verified. |
| `.\.venv\Scripts\python.exe -m repair_assistant.cli compare-retrieval --hosted` | Phase 5 recorded exit 1 with the missing Phase 3 baseline diagnostic. The handoff rechecked the same gate using `require_baseline(Path.cwd())` with no model initialization. |

The handoff reran pytest, Ruff, pip check and `validate-data` and reproduced the results above. The notebook cell compiled during Phase 5. No neural inference or model-weight downloads ran locally. Fake test metrics were confined to temporary directories. The present `artifacts/corpus/{manifest.json,extraction_report.json,chunks.jsonl}` agree on the corpus fingerprint or chunk checksum as applicable, and extraction reports zero errors.

## Graphify

Loaded Ponytail full and Graphify, consulted both existing outputs, and ran `graphify query "search DenseIndex SearchResult Hit evaluate_dev answer_question" --budget 850` before checking the source. Refreshed the same graph with the isolated Graphify 0.9.131 executable:

```powershell
$graphify = '.\.check-deps\graphify-env\Scripts\graphify.exe'
& $graphify extract src/repair_assistant --out . --code-only --no-cluster --no-gitignore
& $graphify cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz
& $graphify diagnose multigraph --graph graphify-out/graph.json
```

The report covers 16 Python files, 236 nodes, 550 clustered edges and 14 communities. It skipped the packaged prompt and used zero semantic tokens. The handoff compared every package Python file with its recorded AST content hash in `graphify-out/manifest.json`, using Graphify's file-hash helper, and matched the graph's source set. Zero new, changed or removed Python files. No update was needed. In the fresh chat, read [AGENTS.md](../AGENTS.md), load Ponytail full and Graphify, and consult the code-only graph before substantive code navigation. Keep data, evaluation files, prompts, logs, credentials and artifacts out of the graph.

## Phase 6 readiness checklist

- [x] Confirm the Phase 5 offline tests, source and prompt fingerprints, synthetic corpus and held-out split.
- [ ] In an eligible free hosted notebook, run or import the [Phase 3 baseline](../docs/hosted_retrieval.md). Verify the real tokenizer cap and index reopen. Retain `artifacts/index/index.json`, `dev_report.json`, `dev_retrieval.jsonl` and the tested runtime lock. Use the same index and dev hash for Phase 5. These artifacts are absent here.
- [ ] Run or import the [Phase 5 dev comparison](../docs/architecture.md). Retain `artifacts/dev_comparison.json` and its `artifacts/dev_comparison_runs/<run-id>/` per-mode JSONL, smoke result, `freeze.json` and tested hosted lock. The comparison measures Hit@5 and Recall@5 over nine answerable dev cases and reports three negatives descriptively. None of those real scores, timing results or artifacts is present. A model-filter or reranker failure invalidates the comparison. Its timing includes BM25 build cost and first-use reranker loading.
- [ ] Complete [Phase 4 hosted citation review](../docs/hosted_answering.md) before end-to-end benchmarking. Retain `artifacts/answers/hosted_smoke.jsonl`, `hosted_smoke_summary.json`, `answer_runs.jsonl` and `citation_review.md`. Verify claim support against the cited text and keep runtime failures separate from abstentions.
- [ ] Resolve the smoke overlap before any work intended to preserve a clean holdout. Existing runbooks use X17 as a descriptive smoke example, but the X17 issue family is reserved for the holdout. No hosted X17 results or tuning were observed here. Use dev-only or independent fixtures for pre-freeze decisions, and reserve the X17 probes for after freeze. If results from elsewhere informed tuning on that family, disclose it before treating the holdout as clean.
- [ ] Once the actual freeze and Phase 6 authorization are available, benchmark all three modes against the same 36 held-out IDs and fixed configuration. Follow [the metric definitions](plan.md) and [evaluation protocol](../docs/evaluation_protocol.md). Preserve permitted raw rows, use 27 answerable and 9 unanswerable cases where applicable, publish measured denominators and timing scope, and manually judge claim support. Report misses and execution errors explicitly.

Public-manual spot checks still await approval. The current benchmark can stay synthetic-only. The latest comparison CLI failure is a missing prerequisite, so there is no measured reranking improvement or regression to report.
