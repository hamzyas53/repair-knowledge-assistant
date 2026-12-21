# Phase 3 checkpoint

**Offline retrieval and scoring tests passed. The measured MiniLM baseline is pending.** No eligible hosted Jupyter session was connected for this run. No real index, dev scores, or tested hosted lock was produced.

## Delivered

- The hosted adapter uses MiniLM with 384-dimensional normalized vectors. It validates token lengths before model calls, rejects non-finite and zero-norm vectors, and encodes in batches of 32. It pins revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, which lists SafeTensors weights. The loader requires those weights and sets `trust_remote_code=False`. [Pinned model files](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
- The Chroma adapter supplies vectors explicitly and disables its embedding function. The published index manifest binds the corpus fingerprint and chunk checksum to the encoder revision, tokenizer, runtime implementation and cosine metric. Rebuilds require consent through `--rebuild` and serialize writers with an exclusive lock. The current generation is published only after the replacement passes count and configuration checks. Superseded or interrupted generations can still take up disk space.
- Retrieval supports exact canonical IDs and aliases, including multi-model records. Chroma applies the model filter before exact cosine ranking, and equal scores sort by chunk ID. This design scans the filtered vectors and is appropriate for this small baseline.
- The CLI adds `build-index`, `search` and `eval-retrieval` behind the explicit notebook flag `--hosted`. Search outputs include run ID, elapsed time, ranks, model, index fingerprint and evidence pointers. No generator is included.

## Recorded local checks

Windows Python 3.11.9. Run from the project root:

| Command | Observed result |
| --- | --- |
| `.\.venv\Scripts\python.exe -m pytest` | 60 passed, 1 hosted integration test skipped. The 15 new offline cases use fake vectors and a Chroma test double. |
| `.\.venv\Scripts\python.exe -m ruff check .` | All checks passed. |
| `.\.venv\Scripts\python.exe -m pip check` | No broken requirements found. |
| `.\.venv\Scripts\python.exe -m repair_assistant.cli validate-data` | 60 tickets, 48 questions, 12 dev/36 test and six verified freeze fingerprints. |
| `.\.venv\Scripts\python.exe -m repair_assistant.cli build-index` | Exit 1 with the required-hosted-runtime diagnostic. It did not create a local index. |

The three runbook Python cells compiled locally. Torch, SentenceTransformers and Chroma were absent from the local core environment. The Phase 2 corpus remains at 72 chunks with SHA-256 `40cf34f2866585c0847a85c340e859ea4d73b9a332dfb6e6db7ed617ad6e72ce`. That file uses the offline token counter. The hosted setup rebuilds the corpus with the pinned encoder tokenizer and records the new fingerprint before indexing.

## Graphify

Loaded Ponytail full and Graphify, read both graph outputs, and queried `graphify query "build_corpus Chunk Tokenizer atomic_write CLI" --budget 750`. Verified the relevant source by direct inspection. Refreshed using the same isolated Graphify 0.9.131 executable:

```powershell
$graphify = '.\.check-deps\graphify-env\Scripts\graphify.exe'
& $graphify extract src/repair_assistant --out . --code-only --no-cluster --no-gitignore
& $graphify cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz
& $graphify diagnose multigraph --graph graphify-out/graph.json
```

The source-only report is current with 10 Python files, 138 nodes, 315 clustered edges and 10 communities. The diagnostic found no missing or dangling endpoints and found 29 same-endpoint relation variants in 344 raw edges. Graphify used zero semantic tokens and still warns about the installed skill version difference.

## Hosted gate

Use the [hosted runbook](../docs/hosted_retrieval.md) in an eligible free notebook. Rebuild the corpus with the actual tokenizer, verify the 180-token cap, create and reopen the Chroma index across processes, run the four smoke queries, and score the frozen dev set. Save the generated corpus, `artifacts/index/index.json` and Chroma database, `smoke.json`, `dev_retrieval.jsonl`, `dev_report.json`, `environment.json` and the tested `requirements-ml.lock`. The runbook lists candidate package pins, with the exact hosted Python and resolved versions to be recorded by the run.

The denominator for both Hit@5 and Recall@5 is nine answerable dev questions. The three other dev rows are descriptive. Real values remain pending. Public-manual checks are still pending source approval. Verify the measured baseline before starting a generator.
