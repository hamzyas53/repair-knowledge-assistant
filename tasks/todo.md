# Implementation checkpoints — Repair Knowledge Assistant

Use sequentially. Each phase is a checkpoint; its standalone prompt contains scoped tasks, verification and handoff. Do not check items until observed. If a hosted run is unavailable, mark pending and do not claim success.

Read [AGENTS.md](../AGENTS.md) and the [Phase 6 handoff](phase-6.md). The project owner reviewed all five claims from the patched Phase 4 smoke and found three unsupported claims. The Kaggle holdout completed and was rescored offline with the project owner's approval of all 158 holdout verdicts.

## Phase 1 — Foundation and data (no dependencies)
- [x] Scaffold minimal Python package and config, with schema validation, pytest and Ruff.
- [x] Save the Ponytail full and Graphify workflow in AGENTS.md. Verify the code-only graph and report.
- [x] Create the source manifest, 60 synthetic tickets and fictional manual fixtures. Record public candidates as pending or excluded.
- [x] Author and review 48 gold questions (12 dev / 36 test). Save the data card and freeze hashes. User spot-checked the labels and approved Phase 1.
Verification: model-free tests + validation CLI; inspect category counts and references.

## Phase 2 — Ingestion (depends on 1)
- [x] Verify page preservation on the original PDF fixture and ticket-to-document mapping.
- [x] Build deterministic chunks with the offline counter, stable evidence keys and reproducible corpus fingerprint.
- [x] Save the extraction summary and inspect synthetic source-to-chunk mapping and error paths.
- [x] Confirm the actual MiniLM token cap on the hosted corpus. The maximum observed was 61 tokens across 72 chunks.
- [ ] Review real public PDF page mappings if approved manuals are added.
Verification: fixture tests, hosted actual tokenizer smoke, rerun produces same IDs.

## Phase 3 — Dense baseline (depends on 2)
- [x] Implement the MiniLM encoder boundary and embedded Chroma cosine index.
- [x] Test build, search, reopen, model filtering and stale indexes with model-free fixtures.
- [x] Run and save the real hosted index, reopen smoke, dev Hit@5/Recall@5 and tested environment.
Verification: fake-model tests + hosted real-model search; no model weights on laptop.

## Phase 4 — Generation (depends on 3)
- [x] Implement the pinned Qwen adapter and bounded context.
- [x] Verify typed citations, abstentions, safe links and error statuses with model-free tests.
- [x] Test unsupported questions, ambiguity, prompt injection and malformed output offline.
- [x] Run the real hosted smoke and review the support for displayed claims. The reviewer marked two supported and three unsupported.
Verification: fake tests plus live hosted cited answers/abstention; review claim support.

## Phase 5 — Improved retrieval (depends on 4)
- [x] Add and test BM25 exact-code-aware tokenization, reciprocal rank fusion and deterministic ties.
- [x] Implement the pinned cross-encoder adapter and test reranking with a fake scorer. Verify baseline ordering behavior, shared model filtering and unchanged prompt and context policy.
- [x] Add and test dev comparison, failure reporting and freeze generation offline. Verify the code-only Graphify graph is current.
- [x] Run the hosted cross-encoder smoke and real dev comparison against the verified Phase 3 baseline. Save actual scores, latency, traces, tested lock and freeze.
Verification: offline ranking tests + real hosted dev metrics/logs.

## Phase 6 — Benchmark (depends on 5)
- [x] Implement and test the model-free metric, coverage and claim-review workflow and the gated hosted runner.
- [x] Verify the actual hosted corpus and index fingerprints, prompt and model revisions, all mode settings and the frozen gold split against the measured dev freeze. X17 holdout-family probes stayed out of pre-freeze decisions.
- [x] Run all three modes on the frozen holdout and verify all 108 records offline.
- [x] Record the measured counts, denominators, timing and errors.
- [x] Record the project owner's approval of all 158 displayed claims' verdicts and publish citation support.
Verification: metric unit tests + matched case IDs/coverage + manual review; no fabricated numbers.

## Phase 7 — Reproducible notebook evaluation, demo and documentation (depends on 6)
- [x] Implement the notebook query cell, citations, retrieval mode selection and result tables. Verify the model-free paths.
- [x] Document fresh runtime setup, source rights, security, limitations and licensing. Preserve a replay from the measured Phase 6 run.
- [x] Run the notebook in a clean eligible hosted session, rerun an edited query in the Kaggle editor, and save the actual smoke exports.
Verification: exact code, paraphrase, ambiguity, missing evidence and runtime failure flow.

The [Phase 7 checkpoint](phase-7.md) records the completed private Kaggle CPU run, its saved exports, a withheld reply and a displayed claim contradicted by its citations. The owner accepted the checkpoint at the start of Phase 9.

The notebook supports reproducibility and demonstration. Phase 9 adds the recruiter-facing web application.

## Phase 8 — Optional OCR (depends on 7)
- [x] Validate synthetic images and extract model/code; require user confirmation.
- [x] Reuse the text path and evaluate 14 separate OCR cases on hosted CPU.
- [x] Record image errors, caveats and text regression results.
- [x] Verify manual file selection and confirmation reset through the live notebook upload widget. The owner confirmed both checks and stopped the CPU session.
Verification: OCR fixtures, low confidence behavior, image validation, no regression.

See the [Phase 8 checkpoint](phase-8.md) for measured results, artifacts and manual verification.

## Phase 9 — Gradio web application (local verification complete, depends on 7)
- [x] Build a responsive Gradio interface using the shared RAG pipeline and citations.
- [x] Verify the local fixture preview, OCR confirmation, safe rendering and model-free failure paths.
- [ ] Verify live web-adapter inference and OCR on eligible hosted compute.

The [Phase 9 checkpoint](phase-9.md) records the Windows browser verification and [fixture screenshots](../docs/ui.md#fixture-screenshots). The owner accepted Phase 9 before starting Phase 10.

## Phase 10 — Deployment packaging and portfolio verification
- [x] Review current free ZeroGPU terms and quotas. The owner confirmed the signed-in account offers ZeroGPU at zero cost.
- [x] Stage an audited candidate and verify the model-free workspace and dependency resolution. Keep the verified notebook evidence and fixture screenshots available.
- [x] Record the frozen benchmark, limitations, reproducibility instructions, résumé bullet and interview explanation.
- [x] Publish to the approved namespace and verify live inference, working citations and the public URL on free ZeroGPU.
- [ ] Verify reliable abstention for unsupported specifications. The live dense probe returned unsupported dimensions and capacity.
- [ ] Verify a GitHub remote after separate owner approval if publishing the source there.

See the [Phase 10 checkpoint](phase-10.md), [deployment review](../docs/deployment.md) and [portfolio evidence](../docs/portfolio.md). The project remains free-only.

## Phase 11 — Recorded examples and OpenRouter live lookup

- [x] **11A · Recorded frontend.** Verified locally: all three recorded outcomes, an expandable source, and responsive keyboard access without an external service. Owner approved. [Record](phase-11.md#11a--recorded-frontend)
- [x] **11B · Reproducible lookup data.** Verified locally: the approved-source projection, exact model and code matches, deterministic export and frozen-data guard. Owner approved. [Record](phase-11.md#11b--reproducible-lookup-data)
- [x] **11C · Edge Function with mocked inference.** Verified locally with mocked replies: request boundaries, claim grounding, source rendering, and the recorded fallback through the UI. Owner approved. [Record](phase-11.md#11c--edge-function-with-mocked-inference)
- [x] **11D · Model adapter and shared quota.** Verified locally: the exact free model payload with stubbed calls and the atomic limits on PostgreSQL 17. `supabase test db` is blocked because this laptop cannot run Docker. Owner approved. [Record](phase-11.md#11d--model-adapter-and-shared-quota)
- [x] **11E · Hosted verification and publication.** Verified publicly at the existing Space URL: recorded examples, the four live probes, and the outage message. CPU Basic needs a paid plan, so the release keeps ZeroGPU and its question box. [Record](phase-11.md#11e--hosted-verification-and-publication)

Follow the [Phase 11 delivery plan](phase-11.md) and the [copy-paste Claude Code prompts](phase-11-claude-prompts.md). Each checkpoint depends on the preceding one. Record evidence in Phase 11 before marking a step complete.

## Definition of done
All mandatory gates verified or clearly pending (pending = not complete). No false citations or unsupported metrics. Corpus/source rights and synthetic labels remain clear. No required paid service or laptop ML inference. User can reproduce and explain architecture and tradeoffs. Resume claim reflects observed evidence only.
