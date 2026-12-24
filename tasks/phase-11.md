# Phase 11 delivery plan

**Status.** Released on 2026-12-24 as Space revision `fe7428a` on free ZeroGPU. [11E record](#11e--hosted-verification-and-publication) Planned on 2026-12-23 UTC. The owner approved 11A and 11B on 2026-12-24. The owner approved 11C the same day. It is implemented locally with mocked inference. Phase 11D is implemented locally with stubbed services and the live switch off. The owner approved it the same day. [11D record](#11d--model-adapter-and-shared-quota) [11A record](#11a--recorded-frontend) · [11B record](#11b--reproducible-lookup-data) · [11C record](#11c--edge-function-with-mocked-inference) [Phase 10 release and live evidence](phase-10.md#workspace-interface-update)

Start with the [Claude Code prompts](phase-11-claude-prompts.md). Run them in order from the repository root and stop for owner review at each checkpoint.

## Decisions

Owner direction, 2026-12-24. The existing Hugging Face Space is the only frontend and the [current live demo link](https://hmzysn-repair-knowledge-assistant.hf.space/) stays the same. Supabase performs retrieval and citation checks. OpenRouter performs live generation. This replaces the earlier GitHub Pages proposal.

Release change, 2026-12-24. This free account cannot run the Space on CPU Basic, and ZeroGPU rejects an app without a GPU function. The owner approved keeping the ZeroGPU question box and adding the recorded and live examples beside it. The hardware and model-free Space choices below describe the original plan.

| Component | Phase 11 choice |
| --- | --- |
| Public frontend | Reuse the Gradio workspace on the existing `hmzysn/repair-knowledge-assistant` Space and keep its public URL, `https://hmzysn-repair-knowledge-assistant.hf.space/`. The Space serves the interface and recorded examples and runs no retrieval or model inference for the new route. Prefer CPU Basic if the owner verifies it is free for this existing Space. The existing free hardware setting can serve the same Gradio app without GPU requests if CPU Basic is unavailable and the owner confirms the configuration is eligible. [Current Space](https://huggingface.co/spaces/hmzysn/repair-knowledge-assistant) · [Spaces hardware and pricing](https://huggingface.co/docs/hub/en/spaces-gpus) |
| Default experience | **Recorded examples** are served from the Gradio bundle and show a cited answer, model clarification, and abstention. They work after the Space wakes, including during a Supabase or model outage. |
| Live experience | An explicit **Run live** control submits the ID of a reviewed synthetic example through the Gradio server. A fresh model call is made when the example requires one. The current full-question ZeroGPU revision stays live until the replacement passes verification. |
| Retrieval and citation checks | One TypeScript Supabase Edge Function named `repair-lookup` selects the evidence, calls the model, and validates every claim and citation before responding. It accepts authenticated requests from the Space server and loads the versioned corpus and lexical rankings from its bundle. Supabase Postgres stores the shared rate counters. [Supabase Edge Functions](https://supabase.com/docs/guides/functions) |
| Live generation | OpenRouter with **Liquid LFM3-1.7B Free**, using the exact API ID `liquid/lfm-3-1.7b:free` and the Liquid endpoint. Both the catalog and endpoint metadata reported zero prompt and completion prices and support for `response_format` and `structured_outputs`. [Model listing](https://openrouter.ai/liquid/lfm-3-1.7b:free) · [Endpoint metadata](https://openrouter.ai/api/v1/models/liquid/lfm-3-1.7b:free/endpoints) |
| Grounding | Reuse the `answer_v2` instructions and the existing Python behavior as the reference for ranking, clarification, claim validation, and source locators. Ship a separate Phase 11 result record and keep the Phase 6 benchmark tied to its original stack. |

OpenRouter describes this endpoint as a reasoning text model and says Liquid may retain prompts and responses for training. Public live inference therefore receives only server-owned example text and approved synthetic passages. The request accepts only an example ID. Visitors cannot forward arbitrary text, images, or documents to this provider through the demo. The owner must verify exact endpoint terms, region, current zero pricing, and eligibility before hosted testing or publication. [Liquid endpoint disclosure](https://openrouter.ai/liquid/lfm-3-1.7b:free) · [Liquid terms](https://www.liquid.ai/terms-conditions) · [OpenRouter terms](https://openrouter.ai/terms)

Use an eligible project operator. No credential sharing, paid routing, credit purchase, trial billing, or quota bypass. The repository's current [hosting rules](../AGENTS.md) name Kaggle and the Phase 10 Space. The owner must explicitly authorize and record the updated hosted scope before any real OpenRouter inference. Local and recorded work can proceed with absent credentials.

## Data and request flow

1. Generate a deterministic release projection from the four approved source files already verified by `deploy/make_space_bundle.py::public_sources`. Reuse `load_config`, `load_sources`, `source_units`, `unit_chunks`, and `OFFLINE_TOKENIZER`. Compare the existing source manifest and frozen fingerprints before processing. Reuse `bm25_ranks` on the model-filtered chunks to stage ordered evidence IDs for each server-owned example. Preserve exact error-code matches and ensure a bare code query includes its matching manual chunk in the five-passage context. Break ties by chunk ID.
2. Bundle only the necessary projection and server-owned examples with the Edge Function. Each source reference preserves the approved source ID, title, original revision, canonical model IDs, source kind, evidence locator, passage, and stable chunk ID. Keep the source fingerprint, projection format version, and separate manifest digest. The Gradio bundle also includes the three recorded examples and their cited excerpts.
3. The visitor uses the Gradio controls. The Space server calls Supabase with a fixed example ID and a dedicated server-only credential. Supabase checks authentication and the request body before resolving the example. Apply the current preflight rules. A question requiring clarification, a hazardous request, or a retrieval with no eligible passages returns a deterministic result before claiming a provider slot.
4. Retrieve up to five passages by the staged lexical ranks, verify model and source membership, and issue request-local `CITE-1` style IDs. Assign all locators, titles and excerpts from the approved projection. Send the system instructions, question, selected model and those complete passages as data to OpenRouter. Cap passage text at 6,000 UTF-8 bytes in total. Drop the lowest-ranked whole passage if needed.
5. Check the provider draft against the allowlisted schema and context. For each claim, match one complete sentence from the body of every cited passage after whitespace normalization. Preserve the current handling of incomplete chunk boundaries, unsafe output text, unknown or duplicate citation IDs, and the 150-word limit. The existing exact-code recovery is allowed for the narrow manual-definition case only after a completed but ungrounded draft. It requires one unique safe sentence from the selected model's approved manual. A provider outage or quota response returns unavailable.
6. Return plain text and typed source metadata. Validate the response at the Gradio server boundary and render the claims and evidence disclosure with the current escaping rules. Display model clarification, abstention, and service unavailability distinctly.

The approved input consists of `data/synthetic/tickets.jsonl`, the three `data/synthetic/manuals/*.json` files, and their allowlisted metadata in `data/sources.json`. Keep private files, unapproved manuals, OCR uploads, credentials, generated indexes, evaluation questions, and answer keys outside deployed artifacts. Use original test fixtures for rejection coverage. The project uses English office-printer documentation and excludes hazardous internal servicing. [Source provenance and rights](../docs/data_card.md#source-rights-and-provenance)

## Contract

The version 1 backend request is `POST /functions/v1/repair-lookup` with `Content-Type: application/json` and exactly `{"example_id":"lark-x17"}`. The handler accepts a body up to 8 KiB. The Space server supplies a dedicated `REPAIR_LOOKUP_SECRET` as a bearer credential over HTTPS. Disable the platform's user-JWT check for this function and enforce the application credential inside the handler before reading the body or reserving quota. Missing or invalid credentials return 401. Gradio handles visitor interaction, so the browser has no direct Supabase call or Supabase CORS configuration. [Supabase service authentication](https://supabase.com/docs/guides/functions/auth#service-to-service-calls)

| Response field | Rule |
| --- | --- |
| `schema_version`, `mode` | `1` and `live` for a function response or `recorded` for a static example. |
| `example_id` | Known server ID. Can be null on invalid requests. |
| `status` | `answered`, `clarification_needed`, `insufficient_evidence`, `unavailable`, or `invalid_request`. |
| `reason_code`, `message` | A stable bounded reason and an app-authored message or null. Map the original fixed clarification to a distinct UI status. |
| `claims` | Each entry has `text` and `evidence_ids`. Every response other than `answered` has an empty claims array. |
| `evidence` | Cited entries have `id`, `title`, `source_kind`, `physical_page` or `ticket_id`, and `passage`. Include only entries referenced by an accepted claim. |

Valid domain outcomes return HTTP 200. Malformed requests use 400, oversized requests use 413, and unsupported methods use 405. A depleted demo or provider quota returns 429 with `unavailable`. A timeout, unavailable route, invalid provider response, or unavailable quota store returns 503 with `unavailable`. A disabled backend or server-side network failure gives the same fallback message. Gradio offers recorded examples by explicit selection and labels their origin.

## Model call and quota

Call `POST https://openrouter.ai/api/v1/chat/completions` from the Edge Function. Store `OPENROUTER_API_KEY` in Supabase secrets. The Space gets the configured `REPAIR_LOOKUP_URL` and the scoped `REPAIR_LOOKUP_SECRET`, which also lives in Supabase secrets. Supabase database credentials stay in the Edge Function. Keep all credentials out of Git, browser bundles, screenshots, and command output. [Hugging Face Space variables and secrets](https://huggingface.co/docs/hub/en/spaces-overview#managing-secrets-and-environment-variables) · [Supabase function secrets](https://supabase.com/docs/guides/functions/secrets)

Use one server-selected model, non-streaming output, a 20-second upstream timeout, and a 2,048-token completion ceiling. Require `response_format.type = "json_schema"` with `strict: true`. The provider draft has exactly three required fields from the current prompt, `status`, `reason_code`, and `claims`. Each claim has `text` and `evidence_ids`. Reject additional properties at both levels. A server-authored string supplies any displayed clarification. Ignore reasoning metadata. Apply all Draft and claim checks even when the provider accepts strict mode. [OpenRouter structured outputs](https://openrouter.ai/docs/guides/features/structured-outputs)

Set `provider.only = ["liquid"]`, `require_parameters = true`, `allow_fallbacks = false`, and `max_price = {"prompt":0,"completion":0,"request":0}`. Use no model fallback list, paid alias, or tools. Verify that these controls and the current provider route behave as expected during approved hosted testing. An unsupported or retired route falls back to recorded mode through the UI. [OpenRouter routing](https://openrouter.ai/docs/guides/routing/provider-selection)

Before sending the one upstream request, atomically reserve one slot in a service-only Postgres function. Start with 30 attempts per UTC day and six attempts per UTC minute for the demo. Count failed and timed-out attempts and skip automatic retries. Commit both counter changes together and protect the RPC and storage from browser access. Create a disabled-by-default live switch controlled by the server. Clarification and recorded examples use zero provider calls. OpenRouter's published free allowance for an account with no credit purchases is 50 requests per day and 20 per minute. [OpenRouter rate limits](https://openrouter.ai/docs/api_reference/limits) · [Supabase invocation pricing](https://supabase.com/docs/guides/functions/pricing)

## Space package and cutover

Add a reviewed Space bundle mode for the Supabase-backed Gradio workspace. Reuse the existing bundle verifier and keep the ZeroGPU packaging target and launch mode available for rollback. The new launch mode serves recorded examples on startup, then calls Supabase only when a visitor selects a live example. Its runtime requirements and Space metadata exclude model dependencies and weight preloads. Verify that the new path registers no `spaces.GPU` callback and reports `ready/supabase` at `/healthz`. [Space configuration](https://huggingface.co/docs/hub/en/spaces-config-reference)

Verify Supabase with approved synthetic probes before switching the existing Space. Preserve the current revision and configuration needed for rollback. Use a parent-checked release and verify the same public URL in an anonymous browser with recorded mode, live examples, and a controlled unavailable-backend case. Report the verified hardware setting independently of the actual inference route. A free Space may still need to wake after inactivity. [Free Space lifecycle](https://huggingface.co/docs/hub/en/spaces-overview#lifecycle-management)

## Acceptance examples

| ID | Fixed question and model | Expected live result |
| --- | --- | --- |
| `lark-x17` | What does X17 mean? · Lark 220 | One grounded claim identifying the saved-destination address mismatch, with the synthetic Lark guide's physical page 2 available to expand. |
| `shared-x17` | What does X17 mean? · Unspecified | Asks which printer model the question refers to. Zero claims and zero provider requests. |
| `lark-tray-depth` | How deep is the Lark 220 with its trays closed? · Lark 220 | Insufficient evidence with zero claims. |
| `lark-long-sheet-preview` | The print dialog previews Letter for a Legal-size job. What document setting should I correct? · Lark 220 | Quotes the sentence about correcting the document page size from physical page 1. Confirm an actual Liquid generation succeeded and passed validation. Treat this as an authored smoke probe and verify against the frozen evaluation question list before using it. |

Only the first three examples appear in the initial recorded collection. Source them from the reviewed Phase 10 evidence and verified synthetic passage. Cite the original deployment revision `ea27dbb8ae1b29803fc60c84f9e6671adc6844db`. The fourth example is available in live mode once the backend is enabled. If the new literal smoke question matches a frozen evaluation question, use a genuinely new synthetic wording and record it before testing. Hosted smoke outcomes are separate from the frozen benchmark.

## Source map

| Start here | Purpose |
| --- | --- |
| [AGENTS.md](../AGENTS.md), [Phase 10](phase-10.md) | Workspace workflow, locked publication scope, verified results, and pending follow-up. |
| [Bundle builder](../deploy/make_space_bundle.py), [ingestion](../src/repair_assistant/ingest.py), [schemas](../src/repair_assistant/schemas.py), [lexical ranking](../src/repair_assistant/lexical.py) | Source allowlist, chunk generation, stable metadata and BM25. |
| [Prompt](../src/repair_assistant/prompts/answer_v2.prompt), [generation](../src/repair_assistant/generation.py), [pipeline](../src/repair_assistant/pipeline.py), [renderer](../src/repair_assistant/render.py) | Draft rules, preflight, exact sentence grounding, recovery and evidence safety. |
| [Workspace](../app.py), [styles](../ui.css), [UI service](../src/repair_assistant/ui.py) | Current layout, controls, model fixtures and stable status wording. |
| [Pipeline tests](../tests/test_pipeline.py), [UI tests](../tests/test_ui.py), [browser tests](../tests/test_ui_browser.py), [bundle tests](../tests/test_space_bundle.py) | Regression cases and existing verification commands. |

Graphify query `answer_question prepare_prompt parse_reply validate_claims source_units unit_chunks LexicalRanker UIService` at budget 900 located the Python source and validation path. The code graph covers `src/repair_assistant` and stays local. The handoff introduces no source modules to refresh.

The planning checks verified all five prompt blocks and 37 local Markdown links. An offline dry run with the existing Python source gate and BM25 ranker produced 72 chunks from the four approved sources. The new Legal/Letter smoke question did not match the frozen question text and ranked the Lark guide's physical page 1 first. `./.venv/Scripts/python.exe -m pytest -q --tb=short` with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` returned 179 passed and seven optional UI or hosted skips. `./.venv/Scripts/python.exe -m ruff check .`, `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data`, and `git diff --check` passed. Data validation matched six frozen fingerprints.

## Checkpoint record

| Phase | Result |
| --- | --- |
| 11A · Recorded frontend | Verified locally and approved by the owner on 2026-12-24. Not committed or deployed. [Record](#11a--recorded-frontend) |
| 11B · Reproducible lookup data | Verified locally and approved by the owner on 2026-12-24. Not committed or deployed. [Record](#11b--reproducible-lookup-data) |
| 11C · Edge Function with mocked inference | Verified locally with mocked replies and approved by the owner on 2026-12-24. Not committed or deployed. [Record](#11c--edge-function-with-mocked-inference) |
| 11D · Model adapter and shared quota | Verified locally on 2026-12-24 with stubbed services and real PostgreSQL. `supabase test db` and the hosted stack are pending. Approved by the owner. Not deployed. [Record](#11d--model-adapter-and-shared-quota) |
| 11E · Hosted verification and publication | Released to the existing Space URL on 2026-12-24 as revision `fe7428a`. Recorded and live examples were verified publicly. The Space stays on ZeroGPU with its question box. [Record](#11e--hosted-verification-and-publication) |

Record changed files, exact commands, outcomes, skipped checks, known limits, and the next phase's prerequisites after each checkpoint. Continue to update the repository's existing docs and checks as required by AGENTS.md.

### 11A · Recorded frontend

The workspace has a **Recorded examples** group in every launch mode. Each button fills the question and model, then shows a saved result through the existing `render_answer` card and evidence disclosure. The buttons skip the lookup queue, so a slow or failed backend cannot block them. The launch defaults, ZeroGPU schedule, dependencies, bundle file list, and benchmark are unchanged.

**Record source.** The outcomes, wording, citation ID, and times come from the owner-quota live captures of Space revision `ea27dbb8ae1b29803fc60c84f9e6671adc6844db` on 2026-12-23. Those capture files sit in the Git-ignored `artifacts/phase-10/live-interface-ea27dbb-owner`, so the outcomes are transcribed into `recorded_examples` in [ui.py](../src/repair_assistant/ui.py). The page 2 excerpt is rebuilt at startup from the checksummed Lark guide, source revision 1.0.0, and matches the captured excerpt. The captures did not save the uncited passages, ranks, or internal reason codes, so the records omit them.

| Recorded example | Result | Claims |
| --- | --- | ---: |
| Cited X17 answer | Answered. CITE-4 expands to physical page 2 of the synthetic Lark guide. | 1 |
| Shared X17 code | Clarification needed. "Which printer model is this for?" | 0 |
| Undocumented tray depth | Insufficient evidence. | 0 |

Changed files are `app.py`, `ui.css`, `src/repair_assistant/ui.py`, `tests/test_ui.py`, `tests/test_ui_browser.py`, and the README, docs, and task files. The hosting text in those documents now names the existing Space instead of GitHub Pages.

The checks set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `GRADIO_ANALYTICS_ENABLED=False`.

| Command | Outcome |
| --- | --- |
| `./.venv/Scripts/python.exe -m pytest -q --tb=short` | 180 passed. Eight skips for the optional UI and hosted runtimes. |
| `./.check-deps/ui-env/Scripts/python.exe -m pytest -q --tb=short -p no:cacheprovider --ignore=tests/test_ui_browser.py` | 181 passed, two hosted skips. |
| `./.check-deps/ui-env/Scripts/python.exe -m pytest -q --tb=short -o faulthandler_timeout=45 -p no:cacheprovider tests/test_ui_browser.py` with `REPAIR_UI_BROWSER=chrome` | Five passed in each of two final runs. An earlier run failed the existing 44 px target assertion at 43.99997 px. The assertion now allows 0.01 px for float rounding. |
| `./.venv/Scripts/python.exe -m ruff check .` and `./.venv/Scripts/python.exe -m ruff format --check app.py deploy src/repair_assistant/ui.py tests/test_ui.py tests/test_ui_browser.py` | Passed. |
| `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | Passed. Six fingerprints verified. |
| `./.venv/Scripts/python.exe -m deploy.make_space_bundle --output artifacts/phase-11/space-recorded.zip` | Built a local ZIP with SHA-256 `76ddd8492620d09b50e4367b6f8472ee1cd7bb076a6a8923d0018e43bd1dd526`. The extracted copy printed `Bundle verified (fixture).` from `space.py --check`, reported `ready/fixture`, and included the recorded group. The Phase 10 archives were not changed. |

The new Chrome test keeps a live lookup blocked while it opens all three examples by keyboard at 1440 px and by click at 390 and 320 px. It checks visible focus, keyboard disclosure of the page 2 excerpt, claim counts, 44 px targets, horizontal overflow, page errors, and that the browser contacts only loopback. The desktop and 390 px screenshots were also reviewed by eye.

Graphify queried `UIService render_answer Source display_text public view` at budget 750. After the change, the dedicated interpreter ran `update src/repair_assistant --no-cluster`, `cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz`, and `diagnose multigraph --graph graphify-out/graph.json`. The graph has 329 nodes, 779 edges, and 14 communities, with zero missing or dangling endpoints and 48 collapsed relation variants. Graphify also reports that this graph uses its older node-ID scheme. A forced rebuild was not run.

**Known limits.** A live lookup that finishes after a recorded example was opened replaces it in the answer panel. The recorded label appears only on recorded results. The public Space has not been updated, and a ZeroGPU run of this change is untested. 11B needs owner review of this checkpoint and no credentials.

### 11B · Reproducible lookup data

[make_lookup_bundle.py](../deploy/make_lookup_bundle.py) exports the data for the Supabase function. It runs the existing `public_sources` approval and fingerprint gate first, then reuses `source_units`, `unit_chunks`, `OFFLINE_TOKENIZER`, `bm25_ranks`, and the pipeline's `shared_code` check. It writes two files and changes no existing module, corpus file, benchmark, or archive.

| File | Contents |
| --- | --- |
| `lookup.json` | 72 passages keyed by chunk ID, and the four server-owned examples with their ordered evidence IDs. |
| `manifest.json` | Format version 1, the source fingerprint, and the SHA-256 of `lookup.json`. |

Each passage has its source ID, title, revision, kind, model IDs, locator, physical page or ticket ID, and text. It also has `error_code` and `body_start`, which the 11C claim checks need for exact code definitions and partial passages. All 72 passages currently start at the beginning of their body. BM25 scores are used for ordering and are not exported.

| Example | Staged evidence, in rank order | Passage bytes |
| --- | --- | ---: |
| `lark-x17` | LARK-07, LARK-09, LARK-06, Lark guide page 2, LARK-08 | 1,117 |
| `shared-x17` | None. Marked `preflight: ambiguous_model` for clarification. | 0 |
| `lark-tray-depth` | LARK-19, LARK-15, Lark guide page 4, LARK-20, LARK-06 | 957 |
| `lark-long-sheet-preview` | Lark guide page 1, Lark guide page 3, LARK-08, LARK-04, LARK-03 | 1,083 |

A bare code question always keeps the selected model's manual definition among its five passages, even if tickets outrank it. The export stops if that definition is missing. The 6,000-byte context cap stays a request-time check for 11C, and every current example is well below it.

The checks set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `GRADIO_ANALYTICS_ENABLED=False`.

| Command | Outcome |
| --- | --- |
| `./.venv/Scripts/python.exe -m deploy.make_lookup_bundle` | Wrote `artifacts/phase-11/lookup`. Manifest SHA-256 `1f5a06a40ee00a8e622e2dd05bb509a8bd96227492c104cced0d019cbd53ba2f`. `lookup.json` is 41,052 bytes with SHA-256 `334b504e832efce84b0f181a4926e0cdd9ddb22e4dc17370623f3cc2d4368a88`. |
| The same exporter in a fresh local clone of `181d335`, with the uncommitted exporter and `ui.py` copied in | Both files were byte-identical. |
| `./.venv/Scripts/python.exe -m pytest -q --tb=short` | 186 passed. Eight skips for the optional UI and hosted runtimes. Six new cases are in [test_lookup_bundle.py](../tests/test_lookup_bundle.py). |
| `./.check-deps/ui-env/Scripts/python.exe -m pytest -q --tb=short -p no:cacheprovider --ignore=tests/test_ui_browser.py` | 187 passed, two hosted skips. |
| `./.check-deps/ui-env/Scripts/python.exe -m pytest -q --tb=short -o faulthandler_timeout=45 -p no:cacheprovider tests/test_ui_browser.py` with `REPAIR_UI_BROWSER=chrome` | Five passed. |
| `./.venv/Scripts/python.exe -m ruff check .` and `./.venv/Scripts/python.exe -m ruff format --check app.py deploy src/repair_assistant/ui.py tests/test_ui.py tests/test_ui_browser.py tests/test_space_bundle.py tests/test_lookup_bundle.py` | Passed. |
| `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | Passed. Six fingerprints verified. |

The new tests cover repeated exports, the pinned manifest digest, approved fields and metadata, model-scoped ranks, the distinct Lark and Mica X17 definitions, and retention of the manual definition. Edited source bytes and an added fifth source both stop the export, even when the added source has a refreshed fingerprint. The Legal/Letter question matches no frozen evaluation question. The other three example questions have no exact match either.

A separate scan of both files found no machine or repository paths, key patterns, URLs, evaluation questions or labels, index data, or excluded manuals.

The Graphify query `bm25_ranks source_units unit_chunks code_models prepare_prompt` at budget 700 located the reused functions. This phase changes nothing under `src/repair_assistant`, so the graph from 11A is still current and was not refreshed.

**Known limits.** Reproduction was checked on Windows only. The pinned digest will show any difference on another platform. Changing the corpus, examples, or format requires a reviewed digest update in the test. In 11C the exporter's default output moved to `supabase/functions/repair-lookup`, so the generated files are now part of the source tree. In 11D the export gained the `answer_v2` system prompt, which changed both digests. The 11D record has the current values.

### 11C · Edge Function with mocked inference

**Function.** [lookup.ts](../supabase/functions/repair-lookup/lookup.ts) holds the version 1 handler and [index.ts](../supabase/functions/repair-lookup/index.ts) starts it. The handler checks the bearer secret before the method or body, reads at most 8 KiB, and accepts one known `example_id`. It then applies the hazard and shared-code gates, verifies the staged evidence, and validates the provider draft. The provider is an injected function. `index.ts` passes none, so this version cannot call a model and answers `live_disabled` when an example needs one. `supabase/config.toml` turns off the platform JWT check for this function.

**Space adapter.** [live_lookup.py](../src/repair_assistant/live_lookup.py) keeps `REPAIR_LOOKUP_URL` and `REPAIR_LOOKUP_SECRET` on the Gradio server. It requires HTTPS outside `127.0.0.1`, refuses redirects, makes one attempt with a 25-second socket timeout, and limits the response to 64 KiB. Every returned passage must match the Space's own approved copy, and every claim must again be a complete sentence in each passage it cites. The result then goes through the existing `render_answer`. The four example questions now live here, and the exporter imports them.

**Workspace.** `app.py` shows **Live examples** and **Run live** only when both variables are set. The defaults and the ZeroGPU path do not set them. Opening a recorded example or selecting **Clear** cancels a pending live run.

| Outcome | HTTP | `status` and `reason_code` |
| --- | ---: | --- |
| Grounded claims or the narrow code recovery | 200 | `answered` with `supported` or `manual_code_definition` |
| Shared code, or the model asks for the printer | 200 | `clarification_needed` with `ambiguous_model` |
| No support for an answer | 200 | `insufficient_evidence` with `unsupported_claim`, `missing_evidence`, `conflicting_evidence`, `unsafe_request`, or `no_context` |
| Rejected request | 400, 401, 405, 413 | `invalid_request` with `invalid_request`, `unauthorized`, `method_not_allowed`, or `request_too_large` |
| Rate limit | 429 | `unavailable` with `rate_limited` |
| Operational failure | 503 | `unavailable` with `live_disabled`, `provider_timeout`, `provider_error`, `evidence_mismatch`, `internal_error`, or a draft rejection such as `invalid_json` or `invalid_citation` |

**Differences from the Python pipeline**

- Staged evidence for the wrong model returns `evidence_mismatch`. Python asks for a model there, but these examples have a fixed model, so the cause can only be bad server data.
- The draft must have exactly the three planned fields. Python also permits `clarifying_question`.
- `JSON.parse` keeps the last value of a duplicated field, while Python rejects the reply. The kept value still passes every check.

The checks set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `GRADIO_ANALYTICS_ENABLED=False`. Deno 2.9.10 was installed from its official release into the Git-ignored `.check-deps/deno` after its published SHA-256 matched.

| Command | Outcome |
| --- | --- |
| `./.check-deps/deno/deno.exe test --no-remote supabase/functions/repair-lookup` | 40 passed with no permissions granted. |
| `deno check`, `deno lint`, and `deno fmt --check` on the function and `tests/lookup_mock_server.ts` | Passed. |
| `deno run` on `index.ts` with a test secret, then three loopback requests | Shared X17 returned 200 clarification, Lark X17 returned 503 `live_disabled`, and a request without credentials returned 401. |
| `./.venv/Scripts/python.exe -m pytest -q --tb=short -p no:cacheprovider` | 223 passed. Nine skips for the optional UI and hosted runtimes. |
| `./.check-deps/ui-env/Scripts/python.exe -m pytest -q --tb=short -p no:cacheprovider --ignore=tests/test_ui_browser.py` | 224 passed, two hosted skips. |
| `./.check-deps/ui-env/Scripts/python.exe -m pytest -q --tb=short -o faulthandler_timeout=60 -p no:cacheprovider tests/test_ui_browser.py` with `REPAIR_UI_BROWSER=chrome` | Six passed. |
| `./.venv/Scripts/python.exe -m ruff check .`, and `ruff format --check` on the changed Python files | Passed. |
| `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | Passed. Six fingerprints verified. |
| `./.venv/Scripts/python.exe -m deploy.make_space_bundle --output artifacts/phase-11/space-live.zip` | Built a local ZIP with SHA-256 `4c4ac95c90578ab3bdcccc66660514bbf00e2c5b01923cf51bff1d9b27ba5aab`. The extracted copy passed `space.py --check`, reported `ready/fixture`, and showed recorded examples without **Run live**. `live_lookup.py` is the one added bundle file because `app.py` imports it. |

[lookup_cases.json](../tests/fixtures/lookup_cases.json) has 33 provider drafts. Deno runs them through the function and pytest runs them through `answer_question`, and both must give the same status, reason, claims, and citations. [test_live_lookup.py](../tests/test_live_lookup.py) covers the adapter over loopback: wrong-model and altered evidence, invalid JSON, 401, 429, 503, redirects, oversize responses, timeouts, and an unreachable service.

The Chrome test starts the real handler on loopback with scripted provider replies and uses **Run live** by keyboard at 1440 px and by click at 390 and 320 px. It checks the recovered X17 citation, the withheld tray-depth figure, clarification without a provider reply, markup in a provider reply, invalid JSON, a rate limit, a timeout, and a stopped service. Recorded examples worked after each failure. The browser contacted only the Gradio origin, and the page and request bodies held neither the secret nor the service address.

Graphify queried `parse_reply Draft manual_code_definition quotable_sentences render_answer UIService` at budget 600. After the change, the 11A `update`, `cluster-only`, and `diagnose multigraph` commands ran again. The graph has 350 nodes and 821 edges, with zero missing or dangling endpoints and 48 collapsed relation variants. It covers Python under `src/repair_assistant` and does not include the TypeScript function.

**Known limits.** No model or hosted Supabase runtime has been used, so real drafts and the deployed function are untested. The live switch, quota, prompt messages, and OpenRouter adapter belong to 11D. The 25-second timeout applies to each socket operation, so a very slow response could take longer. Supabase CLI 3.8.0 was installed afterwards into the Git-ignored `.check-deps/supabase` with a matching SHA-256. Docker Desktop was not installed because this laptop cannot run it yet. Hardware virtualization is off in the firmware, WSL is not installed, and it has 5.9 GB of RAM against Docker's 8 GB requirement. The local Supabase stack and `supabase test db` are therefore blocked for 11D. [Docker requirements](https://docs.docker.com/desktop/setup/install/windows-install/)

### 11D · Model adapter and shared quota

**Adapter.** [openrouter.ts](../supabase/functions/repair-lookup/openrouter.ts) sends one request to `liquid/lfm-3-1.7b:free` with the plan's provider pin, zero price ceiling, strict schema, and 2,048-token limit. It also sets temperature 0 and asks OpenRouter to leave out reasoning text. The quota call and the model call share one 20-second limit. A reply counts only when it finished with `stop`, because a truncated reply can still look like JSON. Errors reported inside a 200 response are handled as failures. The existing draft checks then run unchanged.

**Switch and secrets.** Live calls need `REPAIR_LIVE_ENABLED=true`, `OPENROUTER_API_KEY`, and the `SUPABASE_URL` and `SUPABASE_SECRET_KEYS` values that Supabase supplies. Without all of them the function answers `live_disabled` and sends nothing. The switch is unset. No credential was read or requested.

**Quota.** [The migration](../supabase/migrations/20261224000000_lookup_quota.sql) keeps one counter row in a `private` schema. `reserve_lookup_attempt` locks that row, reads the clock, and adds to both counters or neither. Attempts are never returned, so failed and timed-out calls count. Only `service_role` can run the function, and no API role can read or change the table. A refused reservation returns 429 `rate_limited`. A failed quota call returns 503 `quota_unavailable`. Neither reaches the model.

**Supabase Space mode.** `REPAIR_MODE=supabase` starts the same workspace with recorded and live examples only. The question and model fields show the chosen example and cannot be edited, because this mode has no free-question backend. It imports no model package or `spaces`. If the two lookup variables are absent, it serves recorded examples without **Run live**. `deploy.make_space_bundle --target supabase` differs from the ZeroGPU bundle only in its README, requirements, and manifest. The ZeroGPU target and launch mode are still available.

The checks set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `GRADIO_ANALYTICS_ENABLED=False`. PostgreSQL 17.12 was unpacked into the Git-ignored `.check-deps/postgres`. The publisher lists no checksum that was checked here. Both downloads had SHA-256 `6ae2465747d38647b156ad2465b16a3e463e88e4b22bd8e154333144c7b04ef4`.

| Command | Outcome |
| --- | --- |
| `./.check-deps/deno/deno.exe test --no-remote supabase/functions/repair-lookup` | 45 passed. The five new tests check the exact quota and model requests, the switch, zero requests for shared X17, and each quota and provider failure. |
| `deno check`, `deno lint`, and `deno fmt --check` on the function and `tests/lookup_mock_server.ts` | Passed. |
| `deno run` on `index.ts` without the live switch | Shared X17 returned 200 clarification and Lark X17 returned 503 `live_disabled`. |
| `./.venv/Scripts/python.exe -m pytest -q --tb=short -p no:cacheprovider tests/test_quota_migration.py` | Seven passed on PostgreSQL 17.12. In 100 calls from 20 parallel clients, exactly 6 were accepted from an empty budget, 3 with 27 already used, and 0 with 30 used. |
| The same concurrency tests with the row lock removed from a temporary copy | Failed as intended. 81 of 100 calls were accepted instead of 6. |
| `./.venv/Scripts/python.exe -m pytest -q --tb=short -p no:cacheprovider` | 231 passed. Eleven skips for the optional UI and hosted runtimes. |
| `./.check-deps/ui-env/Scripts/python.exe -m pytest -q --tb=short -p no:cacheprovider --ignore=tests/test_ui_browser.py --ignore=tests/test_quota_migration.py` | 226 passed, two hosted skips. |
| `./.check-deps/ui-env/Scripts/python.exe -m pytest -q --tb=short -o faulthandler_timeout=60 -p no:cacheprovider tests/test_ui_browser.py` with `REPAIR_UI_BROWSER=chrome` | Seven passed. |
| `./.venv/Scripts/python.exe -m ruff check .`, and `ruff format --check` on the changed Python files | Passed. |
| `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | Passed. Six fingerprints verified. |
| `./.venv/Scripts/python.exe -m deploy.make_lookup_bundle` | Manifest SHA-256 `230f42babea618629cc9b7a71fd23e795ca64bd7d06fcee685fb6bfd9559c4f3`. `lookup.json` SHA-256 `4c77b4c2080ead70f97efa798d3f8f09f054104992bdd860ef4a270f9cac07df`. |
| `./.venv/Scripts/python.exe -m deploy.make_space_bundle --target supabase` | Built `artifacts/phase-11/space-supabase.zip` with SHA-256 `18abd26ec4b290be3aede5d7d9e41d99e22a648ef1b97578a9bfed774820578f`. |
| `./.venv/Scripts/python.exe -m deploy.make_space_bundle --target zerogpu --output artifacts/phase-11/space-live.zip` | Built with SHA-256 `21b27bd331688750ac10edca0352635ee5bdce483687fb54eeef4a0003983c43`. Both extracted bundles passed `space.py --check` in fixture and Supabase modes. |
| `uv pip compile` on the Supabase requirements plus `gradio[oauth,mcp]==6.34.0` and `spaces==0.52.1`, for Linux Python 3.12.12 with wheels only | Resolved. The result has no Torch, Transformers, ChromaDB, or NVIDIA package. Nothing was installed. |

The new Chrome test starts the extracted Supabase bundle and the real Edge handler as separate loopback processes. The handler uses the real OpenRouter adapter with stubbed `fetch` replies. It checked `ready/supabase`, the recorded and live examples, keyboard disclosure, and overflow at 1440, 390, and 320 px. It also checked a rate limit, a stopped service, and that the browser contacted only its Gradio origin.

The structural graph is current. `graphify update src/repair_assistant --no-cluster` found no changed file among the 20 scanned.

**Blocked or pending**

- The local Supabase stack and `supabase test db` need Docker, which this laptop cannot run. The quota tests use stand-in roles with Supabase's default grants, so Supabase's real roles and its RPC API still need checking in 11E.
- Supabase CLI 3.8.0 found the migration, but it requires the owner's explicit consent to apply one, even to the local test database. It was not applied through the CLI.
- No OpenRouter request was made. The endpoint's public metadata was read once and still listed zero prices with `response_format`, `structured_outputs`, and `reasoning` support.
- `spaces==0.52.1` sends its ZeroGPU startup report only when the app imports it, and the Supabase mode does not. Whether ZeroGPU hardware accepts such an app is unverified. Prefer CPU Basic in 11E.

**Known limits.** The limits use fixed UTC windows, so up to 12 attempts can fall within a few seconds of a minute change. Reasoning counts toward the 2,048 tokens, so a long one makes that attempt fail. 11E needs the owner's approval of the hosted scope, the OpenRouter and Supabase accounts and terms, the Space hardware, and any commit or push.

### 11E · Hosted verification and publication

**Owner decisions on 2026-12-24.** The owner approved OpenRouter and Supabase hosting, confirmed being at least 18, and accepted the provider terms for this public demo. The lookup gets its own new Supabase project, `hemngfawkupokaacctot`, because the existing project runs an unrelated app. The existing Space moves to CPU Basic and keeps its public link. The branch `phase-11-supabase-lookup` was pushed to GitHub and `main` was left unchanged.

**Read-only checks before any hosted change**

| Check | Observed |
| --- | --- |
| Hugging Face account | `hmzysn`, not PRO, with no payment method enabled. |
| Existing Space | Public at revision `ea27dbb8ae1b29803fc60c84f9e6671adc6844db`, `RUNNING` on `zero-a10g`. `/healthz` returned `ready/live`. This is the rollback revision. |
| CPU Basic | Listed as free. New compute Spaces need a paid plan, but this Space already exists. The change on this account is not yet tested. [Hardware pricing](https://huggingface.co/docs/hub/en/spaces-gpus) |
| Return to ZeroGPU | Free personal accounts in good standing and older than 30 days can host two ZeroGPU Spaces. The return switch is not tested. [ZeroGPU hosting](https://huggingface.co/docs/hub/en/spaces-zerogpu) |
| OpenRouter endpoint | `liquid`, zero prompt and completion prices, operational. OpenRouter and Liquid both require users to be at least 18. [OpenRouter terms](https://openrouter.ai/terms) · [Liquid terms](https://www.liquid.ai/terms-conditions) |

The owner runs [configure_secrets.py](../deploy/configure_secrets.py) to enter the OpenRouter key. It stores the secrets without printing them and leaves live calls off.

**Hosted function on project `hemngfawkupokaacctot`**

The owner entered the secrets. The first live test found that Supabase loads `safeupdate` for API sessions, which rejected the quota function's `UPDATE` without a `WHERE` clause. Each attempt stopped at `quota_unavailable` before any model call. The owner approved [a second migration](../supabase/migrations/20261224010000_quota_update_where.sql) that adds the clause. A read-only query confirmed that `service_role` can run the function, that `anon` and `authenticated` cannot, and that `service_role` has no access to the `private` schema. A direct API call with the publishable key returned 401 permission denied.

These cases went through the protected endpoint and the Space adapter on 2026-12-24. The function requests only `liquid/lfm-3-1.7b:free` from the `liquid` provider.

| Example | UTC | Path | Result | Claims | Source | Seconds |
| --- | --- | --- | --- | ---: | --- | ---: |
| `shared-x17` | 01:09:04 | Preflight, no model call | Clarification needed | 0 | None | 0.7 |
| `lark-long-sheet-preview` | 01:10:47 | Model reply accepted by the validator | Answered, `supported` | 1 | Lark guide page 1 | 9.3 |
| `lark-x17` | 01:11:33 | Model reply accepted by the validator | Answered, `supported` | 1 | Lark guide page 2 | 6.7 |
| `lark-tray-depth` | 01:11:56 | Model abstained | Insufficient evidence, `missing_evidence` | 0 | None | 3.6 |

Four earlier attempts between 01:09:05 and 01:10:07 received HTTP 429 from OpenRouter. Their cause is unknown because the function did not yet log it. It now writes a short provider reason to its private log. The quota counter recorded all seven attempts. With the live switch off, model examples returned `live_disabled` and used no quota.

**Space cutover and rollback**

The reviewed package was published as Space revision `78b3f6ab3bd092d406852dbfa5055ae2fa31bc38`, and all 33 files matched. Hugging Face then refused CPU Basic with HTTP 402, because this account needs a PRO subscription to move the Space to `cpu-basic`. On ZeroGPU the new package stopped with `No @spaces.GPU function detected during startup`. The verified Phase 10 files and `REPAIR_MODE=live` were restored as revision `935a615fce3c62b54b7cbf6cc5a24b698be2fa08`. All 32 files matched, and `/healthz` returned `ready/live` 60 seconds after the rollback started. The public demo was unavailable for a few minutes. The live switch was then turned off.

**Combined release**

The owner then approved adding both example groups to the existing ZeroGPU version. `space.py` passes the lookup client to the live server, and a test confirms that the question box is the only function scheduled on a GPU. The owner's instruction kept the public link unchanged.

| Check | Outcome |
| --- | --- |
| Package | `deploy.make_space_bundle --target zerogpu` built SHA-256 `695d3a61cd84fb6bf6dea25ad2ac50b35da9d57429f34324775f427528b6c0ea`. A scan found no secret, evaluation data, or private path. The model preload entries belong to the GPU question box. |
| Offline checks | Core suite 227 passed and 12 skipped. Quota suite 8 passed. UI environment 230 passed and 2 skipped. Chrome suite 7 passed. Deno 45 passed. Ruff and data validation passed. |
| Release | Revision `fe7428ac59225a1c97d630dedd111b5e055646cc` from parent `935a615fce3c62b54b7cbf6cc5a24b698be2fa08`. All 33 files matched. It was ready on `zero-a10g` after 71 seconds, and the earlier version kept serving during the build. |
| Recorded examples | All three passed in anonymous Chrome at 1360, 390, and 320 px at 01:24 UTC, with keyboard disclosure and no overflow. |
| Live switch off | **Run live** showed "Live lookup unavailable" and used no quota. |

Public **Run live** results in anonymous Chrome on 2026-12-24, requesting `liquid/lfm-3-1.7b:free` from the `liquid` provider:

| Example | UTC | Path | Visible status | Claims | Source | Seconds |
| --- | --- | --- | --- | ---: | --- | ---: |
| `shared-x17` | 01:25:51 | Preflight, no model call | Clarification needed | 0 | None | 1.5 |
| `lark-long-sheet-preview` | 01:26:06 | Model call | Answered | 1 | Physical page 1 | 7.1 |
| `lark-x17` | 01:26:27 | Model call refused with 429 | Live lookup limit reached | 0 | None | 1.5 |
| `lark-tray-depth` | 01:26:42 | Model call | Insufficient evidence | 0 | None | 3.5 |
| `lark-x17`, retry | 01:27:25 | Model call | Answered | 1 | Physical page 2 | 10.1 |

The function log explained the 429: the free model was "temporarily rate-limited upstream". This is shared provider capacity, not the project quota. No GPU notice appeared during live runs. At 01:27:24 the GPU question box was refused with "You have exceeded your ZeroGPU runs limit" while **Run live** answered in the same minute.

The browser never contacted Supabase or OpenRouter, and the page and its requests did not contain the shared secret. The public page also loads Hugging Face's own Space header and Google fonts, which the local app does not.

**Remaining limits.** The GPU question box was not completed on this revision because the anonymous GPU limit had been reached. Its last successful run is in the Phase 10 record. Live examples can hit the provider's shared limit, the 30-per-day budget, or six per minute. The Space sleeps after 48 hours without visits, and a cold start was not measured. `supabase test db` still needs Docker. The model-free Supabase Space package is built and tested but needs CPU hardware.
