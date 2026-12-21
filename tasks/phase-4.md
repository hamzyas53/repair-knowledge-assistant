# Phase 4 checkpoint

**The cited-answer pipeline passed model-free verification. Hosted generation and citation review are pending.** There is no hosted Phase 3 dev report in this workspace. The `answer` command checks the pinned MiniLM index, the traced dev rows and the two reported retrieval metrics before initializing either model. Phase 4 produced no real Qwen answers or measured grounding results.

## Delivered

- `generation.py` prepares the pinned Qwen chat input and strictly parses one JSON object. It uses up to five whole ranked chunks, a 2,048-token input cap, a 200-token output budget, greedy decoding and a 150-word claim limit. The tokenizer is loaded for counting before model weights are needed. Question and evidence are serialized as data, with chat control markers escaped.
- `pipeline.py` runs lookup, model clarification, evidence selection and validation. It abstains when no evidence is available, asks for a printer model on shared codes or model conflict, and routes recognized internal servicing requests to qualified support. It withholds malformed output, citations missing from the exact prompt, and generated links. It returns a separate error state for execution failures. It makes one generation attempt.
- `render.py` derives structured citations from approved manifest records. It identifies the synthetic source and physical page or ticket, and uses a validated manifest HTTPS URL with a physical page fragment where applicable. Model text cannot populate the URL field.
- `answer` emits structured JSON and appends a text-free trace under ignored `artifacts/answers/answer_runs.jsonl`. The trace records request and retrieval IDs, model and prompt hashes, corpus and index fingerprints, device, precision, token counts, stage durations, validation state and error class.

Prompt file `src/repair_assistant/prompts/answer_v1.prompt`, SHA-256 of the system text passed to the model `8ee801d121744f611e144510d81f4ba76726fc0e278ba5c3dc9da1ddf4d26aa5`. Qwen model revision `8ee93c2720648b8ffbb4942ceed829eb72978c29`. The adapter requires SafeTensors and disables remote model code. The Transformers 4.57.3 API and the pinned model files were checked against the published sources. The actual hosted versions and resource usage remain unmeasured. [Pinned Qwen files](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/8ee93c2720648b8ffbb4942ceed829eb72978c29), [versioned Transformers chat template docs](https://huggingface.co/docs/transformers/v4.57.3/chat_templating)

## Recorded local checks

Windows Python 3.11.9. Run from the project root:

| Command | Observed result |
| --- | --- |
| `.\.venv\Scripts\python.exe -m pytest` | 99 passed, 1 existing hosted integration test skipped. Includes 39 model-free Phase 4 tests. |
| `.\.venv\Scripts\python.exe -m ruff check .` | All checks passed. |
| `.\.venv\Scripts\python.exe -m pip check` | No broken requirements found. |
| `.\.venv\Scripts\python.exe -m repair_assistant.cli validate-data` | 60 tickets, 48 questions, 12 dev/36 test and six verified Phase 1 fingerprints. |

The hosted notebook cell compiled locally. Core environment checks found no Torch, SentenceTransformers, Transformers or Chroma. No local model weights were loaded. A fake CLI test rendered a cited synthetic answer and another verified that the missing hosted report blocks model loading. Other tests exercise malformed JSON, missing, duplicated, unknown and trimmed-out citations, untrusted chat markers, model mismatches, empty evidence, overflow, abstention and operational errors.

## Graphify

Loaded Ponytail full and Graphify. Consulted the existing graph and report, ran `graphify query "SearchResult Hit Chunk EvidenceKey open_index search CLI" --budget 850`, then cross-checked code. Refreshed the same isolated code-only graph:

```powershell
$graphify = '.\.check-deps\graphify-env\Scripts\graphify.exe'
& $graphify extract src/repair_assistant --out . --code-only --no-cluster --no-gitignore
& $graphify cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz
& $graphify diagnose multigraph --graph graphify-out/graph.json
```

The current report covers 13 Python source files, with 201 nodes, 459 clustered edges and 11 communities. It skipped the packaged prompt and used zero semantic tokens. The diagnostic found no missing or dangling endpoints and showed 35 same-endpoint relation variants in 494 raw edges. The isolated Graphify 0.9.131 executable still warns about the installed skill version difference.

## Hosted gate and review

1. Complete the [Phase 3 hosted retrieval baseline](../docs/hosted_retrieval.md). Keep its real index, traced dev rows and scores together.
2. Run the [Phase 4 smoke cell](../docs/hosted_answering.md) in that eligible notebook. Save `hosted_smoke.jsonl`, `hosted_smoke_summary.json`, the trace and `citation_review.md`. Review the exact-code and paraphrase responses and the ambiguous-model and missing-evidence statuses. Record rejected replies, unsupported claims and runtime failures as observed.

Schema and membership checks confirm that citations point into the exact context. Claim support still needs human review against source text. The service rule covers common risky wording, and greedy decoding can still produce invalid or unsupported content. Public-manual checks remain pending source approval. No Phase 5 work was started.
