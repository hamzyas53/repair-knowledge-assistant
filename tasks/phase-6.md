# Phase 6 handoff — Held-out benchmark

**Phase 6 complete.** The hosted holdout has all 108 case records, the project owner approved the full citation worksheet, and the final offline rescore preserved the nine case errors. [Final checkpoint](#approved-citation-review-and-final-rescore)

## Frozen inputs

| Input | Verified setting |
| --- | --- |
| Source and gold data | Validated all six approved file hashes. Original synthetic corpus with 60 tickets, 12 manual pages and three models. Dev 12 (9/3) and test 36 (27/9). Full question file SHA-256 `12685dc2af448313fdaffa9fe69038bba60f089377a5ce777d086589deee256c`. |
| Local corpus artifact | 72 chunks, fingerprint `32aaf0678ba5b46c96439969397cd1ea7b073cb6b3853bc3b0e5dd3430bfe5e7`, chunk-file SHA-256 `40cf34f2866585c0847a85c340e859ea4d73b9a332dfb6e6db7ed617ad6e72ce`. The offline counter uses the 180-token cap and 30-token overlap. Hosted corpus and index fingerprints remain pending. |
| Encoder | `sentence-transformers/all-MiniLM-L6-v2` at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. 384 dimensions, normalized vectors, cosine scoring and 256-token encoder limit. |
| Retrieval | Dense, BM25+dense fusion, and fusion+rerank. Channel depth 15, fused depth 20, RRF constant 60, chunk-ID tie-break and final k=5. Cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2` at `233902d25c440f23af6f7d6e94d2946bac0bee0a`, batch 8 and pair limit 512. |
| Generation | Greedy `Qwen/Qwen2.5-1.5B-Instruct` at `8ee93c2720648b8ffbb4942ceed829eb72978c29`, 2,048 input tokens and 200 output tokens. Loaded `answer_v1` system-prompt SHA-256 `8ee801d121744f611e144510d81f4ba76726fc0e278ba5c3dc9da1ddf4d26aa5`. |

## Implementation

- `benchmark --hosted --confirm-reviewed` checks the measured baseline, comparison, tested lock and reviewed hosted-answer artifacts and runs the existing retrieval and answer functions on matched case IDs. It saves three standalone retrieval trials and one end-to-end attempt per case and mode. A dev-only warm-up precedes timed work.
- `score-benchmark RUN_ID` works offline against saved, hashed per-mode rows. It checks coverage, computes Hit@5 and Recall@5, treats execution errors as failures, scores abstention and clarification, counts citation ID validity before and after validation, and reports latency and sample counts.
- Review IDs are tied to individual displayed claims. The scorer requires one human verdict per claim, with an evidence note for each completed review. It leaves support pending during review. Citation IDs from malformed drafts that cannot be parsed are unmeasurable and counted separately. The [protocol](../docs/evaluation_protocol.md) documents timing and review decisions.
- Updated the hosted runbook probes and the two opt-in retrieval tests to use dev issue families or an independent conflict probe before freeze. Existing model-free X17 fixtures exercise behavior locally. No held-out inference or tuning occurred in this phase.

## Observed checks

From the project root, using the existing environment:

| Command | Observed result |
| --- | --- |
| `.\.venv\Scripts\python.exe -m repair_assistant.cli validate-data` | Passed. Approved data and split counts matched all six fingerprints. |
| `.\.venv\Scripts\python.exe -m pytest` | 122 passed, two skipped. Skips require eligible hosted MiniLM/Chroma and cross-encoder runtimes. New tests cover gates, metric denominators, citation validity, review completeness, matched mode coverage and tamper detection. |
| `.\.venv\Scripts\python.exe -m ruff check .` | Passed. |
| `.\.venv\Scripts\python.exe -m ruff format --check src/repair_assistant/evaluate.py tests/test_evaluate.py` | Passed for both new Python files. |
| `.\.venv\Scripts\python.exe -m ruff format --check --output-format concise .` | Exit 1. Ruff reported 24 pre-existing files with formatting differences. Kept the existing formatting outside the new files to avoid churn. |
| `.\.venv\Scripts\python.exe -m pip check` | No broken requirements. |
| `.\.venv\Scripts\python.exe -m repair_assistant.cli benchmark --hosted --confirm-reviewed` | Gate probe exited 1 with “Complete the hosted Phase 3 retrieval baseline for this index first.” No benchmark directory or model initialization resulted. |

Compiled all six Python cells in the four updated hosted and evaluation runbooks. That check verified Python syntax. The cells still need execution in the eligible hosted environment.

## Graphify

Loaded Graphify and Ponytail full. Consulted the existing report and ran the following query before tracing the paths in source:

```powershell
$graphify = '.\.check-deps\graphify-env\Scripts\graphify.exe'
& $graphify query "compare_dev require_baseline evaluate_dev answer_question AnswerTrace ranked_hits" --budget 1200
$env:GRAPHIFY_OUT = (Resolve-Path -LiteralPath 'graphify-out').Path
$env:GRAPHIFY_NO_TIPS = '1'
& $graphify update src/repair_assistant --no-cluster
& $graphify cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz
& $graphify diagnose multigraph --graph graphify-out/graph.json
```

The first Phase 6 update with Graphify 0.9.131 incrementally extracted five new or changed files. The 17 Python files matched the AST manifest hashes and graph sources. That report showed 273 nodes, 631 edges, 12 communities and zero semantic tokens. The diagnostic reported zero missing or dangling endpoints and 44 same-endpoint relation variants collapsed by the graph representation. The tool also reported that the installed skill revision predates the binary. The graph remains Git-ignored and excludes the held-out data.

## Pending gates

The local artifacts directory contains only the offline corpus build. Obtain or produce the real MiniLM-tokenized corpus and index plus matching measured Phase 3 dev baseline in an eligible free notebook. Complete the Phase 4 hosted smoke review and Phase 5 dev comparison, including their traced results and tested freeze/lock. Confirm those results came from dev or independent smoke probes before running the 36 held-out cases in each mode. Complete the per-claim review and publish the measured aggregates. Until then, retrieval quality, citation validity and support, abstention/error rates and warm latency have no measured held-out values. [Results status](../docs/results.md)

Phase 6 is at handoff for review. The notebook, OCR, web application and deployment work remain queued for their own checkpoints.

## Standalone prompt follow-up

The runner and scorer now generate `review_claims.csv`, `test_runs.jsonl`, `metrics.json`, and a sanitized `comparison.md` under each completed benchmark run directory. Per-mode rows, `run.json`, the tested lock and the compatibility `report.json` remain available. The CSV carries the exact displayed claim, cited IDs and source/page or ticket/chunk locators. The scorer checks coverage, matches every worksheet row to a saved claim, and retains completed legacy JSONL verdicts when creating the CSV. Edit the verdict and note columns to complete review.

Reports now give explicit answered, false-answer and error counts, diagnostic counts by frozen question category, and per-mode quality target checks. False answers count displayed answers on unanswerable cases. The category review also reports answers with unsupported claims. Device and generator precision are checked against the saved traces. [Protocol](../docs/evaluation_protocol.md) · [Limitations](../docs/limitations.md)

| Follow-up command | Observed result |
| --- | --- |
| `./.venv/Scripts/python.exe -m pytest tests/test_evaluate.py` | 6 passed. Fixture tests covered CSV review and legacy import, category errors, zero denominators, worksheet identity, artifact coverage, and sanitized output. |
| `./.venv/Scripts/python.exe -m pytest` | 124 passed and two hosted tests skipped. |
| `./.venv/Scripts/python.exe -m ruff check .` | Passed. |
| `./.venv/Scripts/python.exe -m ruff format --check src/repair_assistant/evaluate.py tests/test_evaluate.py` | Both changed Python files passed. |
| `./.venv/Scripts/python.exe -m pip check` | No broken requirements. |
| `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | Passed. All six approved hashes matched. |
| `./.venv/Scripts/python.exe -m repair_assistant.cli benchmark --hosted --confirm-reviewed` | Exit 1 at the missing Phase 3 hosted baseline gate. The Phase 6 notebook cell compiled. |

Queried `graphify query "run_benchmark score_benchmark score_mode CaseRun ClaimReview" --budget 680`, then ran the same incremental update, cluster and diagnostic commands above. One changed Python source file was extracted. The 17 Python files match the AST manifest. The refreshed graph has 275 nodes, 645 edges, 15 communities, zero missing or dangling endpoints and 46 collapsed same-endpoint relation variants.

Keep the saved run directory and matching hosted corpus for review. The shareable report contains aggregates without claim text or notes. Actual benchmark files and metrics remain pending the Phase 3–5 hosted artifacts and eligible execution, followed by human citation review.

## Kaggle continuation

Used a private Kaggle input with the approved synthetic corpus, project code and 12 dev questions. The test split was excluded from the upload. Kaggle ran on CPU with Python 3.13.18. The base image could not bootstrap `ensurepip`, so the notebook created the virtual environment with `python -m venv --without-pip .venv` and installed pip through the host's `python -m pip --python .venv/bin/python install pip`. The runbook's pinned direct packages installed successfully and `pip check` passed. The archive contains the tested lock.

Phase 3 ran the hosted `build-index --prepare-corpus`, reopened the same index with `build-index`, verified four dev-family search probes, and ran `eval-retrieval`. All CLI runs used `--hosted` and CPU. The corpus had 72 chunks and a maximum of 61 actual encoder tokens per chunk. The hosted integration command was `REPAIR_RUN_HOSTED=1 .venv/bin/python -m pytest -m hosted -k real_embeddings_and_chroma`. It reported one passing test, 125 deselected, and three warnings.

Dense dev Hit@5 was 9/9 and Recall@5 was 1.0 over nine answerable dev questions. Phase 3 preserved all 12 dev traces, the model-filter smoke, the index and corpus, and the runtime record. The index fingerprint is `9b5791e4f553b6850e08d2c3b623b6fc06f47e6a83ad7f746cc58daa8d71904c` and the hosted corpus fingerprint is `18ac2f12a26440cda5fe7212f7e00d2507f8a100e191a333e975f31389f4e463`. Verified the downloaded ZIP and reproduced the offline `require_baseline` gate from its contents. The local archive is `artifacts/hosted-kaggle/phase-3-baseline-artifacts.zip`.

Phase 4 ran all four dev or independent smoke probes through `answer --hosted --device cpu` using the pinned Qwen model in float32. Manual lookup, paraphrase, and missing evidence returned `invalid_json` with 103, 106, and 90 generated tokens respectively. The model-conflict probe returned `insufficient_evidence` with reason `conflicting_models` and asked for the model before generation. The validator withheld every generated reply. There were zero displayed claims to review. The three errors, all traces and the summary are in the verified `artifacts/hosted-kaggle/phase-4-hosted-smoke.zip`.

Phase 5 ran `compare-retrieval --hosted --device cpu`, then a dev-family model-filter smoke using `search --mode hybrid_rerank --hosted --device cpu`. Each mode had 12 traces and scored 9/9 Hit@5 and 1.0 Recall@5 over the same nine answerable dev cases. These dev scores show no improvement among modes. The hosted `verify_dev_freeze` gate passed, and the downloaded freeze and trace hashes independently matched. Freeze SHA-256 `f1cf9a9ec7458fead197b61ef827ac761ffd65faee43510926fec304c6e8e56f`. The hosted command `REPAIR_RUN_RERANK=1 .venv/bin/python -m pytest -m hosted -k hosted_cross_encoder_smoke` reported one passing test, 125 deselected, and two warnings. The verified archive is `artifacts/hosted-kaggle/phase-5-dev-comparison.zip`.

The frozen prompt, model revisions, retrieval settings and context budget remained in force. The held-out cases stayed local. Phase 6 still requires a passing Phase 4 cited-answer smoke and human evidence review before the benchmark. No held-out results were produced.

## Local recheck and diagnostic handoff

Used Ponytail full and queried the current code graph with `graphify query "QwenGenerator generate parse_reply answer_question verify_answer_smoke" --budget 850`. The AST manifest still matches all 17 Python files. No Python source changes were needed for this recheck. `./.venv/Scripts/python.exe -m ruff check .` passed.

Validated the three downloaded ZIPs and reran the offline baseline check from a temporary extraction. The archived freeze hash and static configuration matched the checked-in settings and frozen dev split. Each mode's 12 dev rows matched its recorded trace hash and the same frozen dev IDs. The saved smoke archive still fails the Phase 4 gate. Its three validation errors left zero displayed claims, and it has no citation review.

The last Kaggle cell was a format-only diagnostic for the existing Legal-paper dev probe. It was set up to save `/kaggle/working/phase-4-format-diagnostic.json` and print whether the output had a single JSON code fence, whether it started or ended with JSON object delimiters, and the JSON parser error. This chat could not reconnect to the local Kaggle tab, and the diagnostic was absent from the downloaded artifacts. Retrieve the diagnostic before choosing a fix. The recorded `invalid_json` reason alone does not identify the format failure.

The user reported `NameError: name 'run' is not defined` from the original diagnostic cell. My cell depended on a helper defined in an earlier cell, so this attempt stopped before model inference. The replacement at `artifacts/hosted-kaggle/phase-4-diagnostic-cell.py` invokes the project environment directly, checks for the saved baseline and prints format metadata for the existing dev probe. The cell and embedded probe compiled locally. Stubbed fenced and malformed replies produced the expected classifications without loading a model. The live diagnostic still needs to run in Kaggle because local browser access is unavailable in this chat.

The next Kaggle session had lost the environment or baseline files. After the user restored the Chrome window, attached a private recovery input from `artifacts/hosted-kaggle/phase-6-dev-recovery.zip`. The verified ZIP contains the same 12 dev cases, saved Phase 3 index and lock, Phase 4 failed smoke and Phase 5 freeze. The recovery cell checks the Python version, reinstalls the saved lock in the notebook virtual environment, and starts the one-question format probe. It does not need a new dev index build.

## Recovery and post-fix smoke

The recovered Python 3.13.18 CPU session matched the saved package lock and passed `pip check`. The Legal-paper diagnostic produced 103 tokens inside one Markdown code fence. The enclosed draft passed schema and citation-ID validation. Updated `parse_reply` to unwrap one exact outer fence before applying duplicate-key, schema, citation, length and text checks. Local verification used `./.venv/Scripts/python.exe -m pytest` (125 passed, two hosted skips) and `./.venv/Scripts/python.exe -m ruff check .` (passed). The prompt hash stayed `8ee801d121744f611e144510d81f4ba76726fc0e278ba5c3dc9da1ddf4d26aa5`. Graphify incrementally updated the Python graph after the code change. All 17 source hashes matched the AST manifest, with 270 nodes, 645 edges, 14 communities, no dangling or missing endpoints and 46 collapsed relation variants.

The notebook used the exact locally tested parser source (normalized SHA-256 `c8c32df5ed5f8d4c16b306f1e0c0ad794a01903947bb7435c9be7d0090c33a0b`). The replay verified the measured Phase 5 freeze, then reran the four original smoke probes with `answer --hosted --device cpu`. All four returned exit code 0. The manual lookup and paraphrase produced two claims each. The ambiguous-model probe asked for the printer model. The missing-evidence probe answered with a 78 mm estimate, which the cited passages do not provide. Three generated replies passed pre-display validation. The validator checks citation IDs and response structure, and human review assesses support.

Downloaded and verified `artifacts/hosted-kaggle/phase-4-fixed-smoke.zip`. The five displayed claims and their exact synthetic passages are in `artifacts/hosted-kaggle/phase-4-smoke-review.md` awaiting user verdicts. The Phase 6 evaluation input bundle was validated locally and remains outside Kaggle until the dev citation review is recorded.

The project owner returned five verdicts in order: unsupported, supported, supported, unsupported, unsupported. Recorded the review in `artifacts/hosted-kaggle/citation_review.md`, with SHA-256 `159408c6e7ddb26efb4e1c5ee4d6b3cffcbc03d77005b2a679d85bd1557aafcf`. The verified benchmark input ZIP combines the archived baseline, patched generator, reviewed smoke, measured freeze and original frozen evaluation files. The ZIP passed integrity verification, and `frozen_questions`, `require_baseline` and `verify_answer_smoke` passed from a temporary extraction. The user authorized the held-out run with the documented smoke failures.

Attached `phase-6-reviewed-benchmark-input.zip` as a private Kaggle input and launched `python -m repair_assistant.cli benchmark --hosted --device cpu --confirm-reviewed` through the notebook's benchmark cell. Kaggle passed the review and frozen-configuration checks before starting the 36 cases in each of the three modes. As of launch, no held-out results or citation verdicts were available.

Monitoring stopped at the project owner's request while the notebook cell was still running. Use the [fresh-chat handoff](phase-6-resume.md) for the archive download and offline verification.

## Verified holdout and offline rescore

Kaggle finalized run `dc37779c16e44a78b79f382c5b38513f` at `2026-12-20T22:15:50.538223+00:00`. The notebook cell creates its ZIP after the benchmark process writes the report. The downloaded ZIP contains that finalized report and all 36 records in each mode, so leaving the editor did not truncate benchmark output. The owner reported about 2 h 15 min for the full session and at least 1 h 18 min for the benchmark cell. Those are user-reported wall times. The independently recorded timestamps establish completion, and the reported latency metrics come from the saved per-attempt timings.

Preserved the original ZIP under `artifacts/hosted-kaggle/phase-6-benchmark-dc37779c16e44a78b79f382c5b38513f.zip`. Its SHA-256 is `7662d3ba37cd094726d1b1a2cf5eb10a10820c8a3e92e4366a06bf177fb62f2b`. Checked CRCs and the exact 11 archive members before extracting the ten run files. Confirmed the measured dev freeze, tested dependency lock, reviewed smoke hashes, retrieval smoke hash, trace hashes, 36 frozen IDs per mode, and three retrieval trials per case. The run used Kaggle CPU and float32 greedy generation with the frozen settings.

| Command | Observed result |
| --- | --- |
| `./.venv/Scripts/python.exe -m repair_assistant.cli score-benchmark dc37779c16e44a78b79f382c5b38513f` | Exit 1 with run status `failed` and citation review `pending`. All ten run files match the notebook ZIP byte for byte after rescoring. There were three `invalid_schema` answer errors in each mode and no retrieval trial failures. |
| `./.venv/Scripts/python.exe -m pytest` | 125 passed and two hosted-only tests skipped. |
| `./.venv/Scripts/python.exe -m ruff check .` | Passed. |
| `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | Passed. Verified all six approved data hashes. |
| `./.check-deps/graphify-env/Scripts/graphify.exe query 'score_benchmark CaseRun read_claim_reviews render_comparison' --budget 480` | Consulted the existing code-only graph. All 17 Python source hashes matched its AST manifest. The binary reported an older installed skill revision. No Python source changed. |
| `./.check-deps/kaggle-env/Scripts/kaggle.exe kernels files hmzysn/notebook1b01d46492 --page-size 200` | Browser OAuth was already configured for `hmzysn`. Kaggle CLI 2.2.5 returned exit 0 with an empty saved-output listing. The downloaded draft-session archive provided the completion record. |

The local run directory `artifacts/benchmark_runs/dc37779c16e44a78b79f382c5b38513f/` contains the canonical `review_claims.csv` and its companion `review_evidence.html`. The companion shows each exact displayed claim beside the corresponding source passages. Verified all 225 citation references against the saved prompt context mappings and the matching hosted corpus. All 158 holdout verdicts are pending. Edit only the CSV's `verdict` and `note` columns. [Measured results](../docs/results.md) · [Review handoff](phase-6-resume.md)

## Draft citation review prepared

The local run directory now has `review_claims_draft.csv` and `review_evidence_draft.html`. The assistant drafted one suggested verdict and evidence note per displayed claim and flagged 28 judgments for priority review. The review considers the cited passages, the claim's qualifiers and any model or ticket identity implied by the question. The project owner can approve the draft or return corrections by worksheet row number. The official CSV and published metrics still show citation support pending.

Validated the draft with `repair_assistant.evaluate.score_benchmark` in a temporary copy of the frozen data and saved run. The scorer accepted all 158 rows and reproduced the original trace hashes and `failed` run status. Verified the official worksheet and report against the original ZIP before generating the draft. `./.venv/Scripts/python.exe -m pytest` reported 125 passed and two hosted-only skips. `./.venv/Scripts/python.exe -m ruff check .` and `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` passed, with all six approved data hashes verified. `./.check-deps/graphify-env/Scripts/graphify.exe query 'read_claim_reviews claim_ids score_benchmark' --budget 420` located the scorer's review checks. The code graph still matches all 17 Python files.

## Approved citation review and final rescore

The project owner reviewed flagged judgments, supplied corrections and signed off on the full assistant-drafted worksheet. Applied all 158 verdicts to `artifacts/benchmark_runs/dc37779c16e44a78b79f382c5b38513f/review_claims.csv` and paired them with the cited passages in `review_evidence.html`. The approved CSV SHA-256 is `86318f9a3f10a3ab1471de9d5829e607df73eb5d7cc402dd9175f54d0e05083e`. The worksheet contains 94 supported, 62 unsupported and two unclear claims. Dense scored 32/53, hybrid 32/54 and hybrid with reranking 30/51. All three missed the 90% citation support target. [Published results](../docs/results.md)

| Command | Observed result |
| --- | --- |
| `./.venv/Scripts/python.exe -m repair_assistant.cli score-benchmark dc37779c16e44a78b79f382c5b38513f` | Exit 1 with run status `failed` and citation review `complete`. The reports include all nine `invalid_schema` errors and zero retrieval failures. |
| `./.venv/Scripts/python.exe -m pytest` | 125 passed and two hosted-only tests skipped. |
| `./.venv/Scripts/python.exe -m ruff check .` | Passed. |
| `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | Passed with all six approved data fingerprints verified. |
| `./.check-deps/graphify-env/Scripts/graphify.exe query 'score_benchmark read_claim_reviews citation_support' --budget 380` | Consulted the existing graph and checked all 17 AST hashes against the Python files. The installed skill is older than the binary. No Python files changed. |

Verified that the raw traces, merged case records, run metadata and dependency lock still match the original archive byte for byte. The archive preserves the pre-review output for provenance. Scoring used the saved frozen run without new hosted execution. This closes Phase 6 with the observed quality shortfalls documented. Phase 7 remains queued.
