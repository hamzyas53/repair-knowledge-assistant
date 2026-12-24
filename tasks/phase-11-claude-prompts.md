# Claude Code prompts for Phase 11

Open Claude Code in the repository root. Paste one prompt at a time. Read the [Phase 11 delivery plan](phase-11.md) for the fixed model and provider, API contract, corpus rules, release checks, and current checkpoint status. The Phase 10 Hugging Face service and benchmark artifacts are the verified baseline.

## 11A. Recorded frontend

```text
Work in the Repair Knowledge Assistant repository. Read AGENTS.md, tasks/phase-11.md, tasks/phase-10.md, docs/ui.md, app.py, and ui.css. Load the installed Ponytail full and Graphify skills as instructed by AGENTS.md. State a short plan. Implement Phase 11A only.

Add a model-free Recorded examples experience to the existing Gradio workspace. Reuse its layout, controls, result rendering and evidence disclosures. Use the vetted Phase 10 outcomes and the checked-in synthetic manual page to create the three records, with their original revision and source metadata. If a capture file is absent, use the checked-in evidence and describe the resulting fixture honestly. Keep the current launch defaults and ZeroGPU mode working.

Make X17 show the page 2 definition and an expandable excerpt. Show clarification for shared X17 and zero claims for missing tray depth. Preserve visible focus, keyboard disclosure, and safe text rendering. The recorded lookups must work on loopback without Supabase, OpenRouter, or model weights. The new live mode can wait for a later phase.

Run model-free checks and an isolated Chromium smoke at desktop and 390 px, including keyboard access and each example. Check the 320 px layout for horizontal overflow. Run offline pytest, Ruff and validate-data as described in AGENTS.md. Record exact commands and outcomes in tasks/phase-11.md, update the 11A checklist in tasks/todo.md, and stop for review. Leave the existing Gradio deployment, benchmark, dependencies and local changes intact. Do not deploy, commit, or push without the approval required by AGENTS.md.
```

**Checkpoint.** The three documented example outcomes render with no external service. One current visual path and its phone layout have been verified.

## 11B. Reproducible lookup data

```text
Continue in the Repair Knowledge Assistant repository. Read AGENTS.md, tasks/phase-11.md, the 11A checkpoint and checklist, deploy/make_space_bundle.py, src/repair_assistant/ingest.py, src/repair_assistant/lexical.py, src/repair_assistant/schemas.py and the existing bundle and retrieval tests. Load Ponytail full and Graphify. State a short plan. Implement Phase 11B only.

Add a small offline Python exporter for the Supabase function bundle. Reuse the original four-source approval and frozen fingerprint check from public_sources, the existing source units and chunker, and bm25_ranks. Build the server-owned preset map from the Phase 11 acceptance table. Compute stable lexical ranks for the selected model and retain the exact eligible manual evidence for a bare code query. A shared code with no model must be marked for clarification. Include only the approved data fields described in the plan, with stable source and chunk locators and a reproducible manifest digest. Use the current public corpus only. Leave the existing corpus, benchmark, release archive and Python interfaces intact.

Verify repeated exports are byte-identical, that altering reviewed source bytes or adding an unapproved source fails closed, and that the Lark and Mica X17 definitions remain distinct. Confirm the Legal/Letter smoke prompt is distinct from frozen evaluation questions. Inspect the proposed bundle for private paths, keys, excluded manuals, benchmark material and generated indexes. Add only the focused tests needed for the exporter. Run offline pytest, Ruff and validate-data, record actual commands and results in tasks/phase-11.md, update 11B in tasks/todo.md, and stop for review. No remote changes, deployment or inference.
```

**Checkpoint.** The approved fixture manifest and rankings can be reproduced on a clean checkout. Evidence metadata matches the synthetic source.

## 11C. Edge Function with mocked inference

```text
Continue in the Repair Knowledge Assistant repository. Read AGENTS.md, tasks/phase-11.md, the 11A and 11B checkpoint records, the Phase 11 projection, src/repair_assistant/prompts/answer_v2.prompt, generation.py, pipeline.py, render.py, ui.py and the relevant Python tests under tests/. Load Ponytail full and Graphify. State a short plan. Implement Phase 11C only.

Create the repair-lookup Supabase Edge Function and the version 1 server-to-server JSON contract defined in the plan. Verify the dedicated bearer credential before reading the request. Accept only a server-owned example_id and an 8 KiB body limit. Handle methods and invalid inputs. Resolve the fixed example and model, select the staged evidence, and preserve the deterministic shared-code and safety gates. Implement validation of a mocked provider Draft using the existing Python behavior as reference. Check citation membership and uniqueness, exact complete body sentences, disallowed content and safe metadata. Preserve the narrow manual code-definition recovery after a completed draft with unsupported claims. Keep operational failures distinct from insufficient evidence.

Connect Gradio's explicit Run live control through a Python server adapter that holds the Supabase URL and scoped secret. Validate the typed response and apply the existing escaped rendering. Keep recorded mode functional when the backend is disabled or unreachable. Simulate missing and invalid caller credentials, timeouts, invalid JSON, wrong-model evidence, an unsupported tray-depth claim, and a rate-limit response. Check browser escaping and response redaction. Confirm the browser only contacts its Gradio origin. Run Deno tests and isolated desktop and mobile Chrome checks with mocked responses. Run the offline repository checks, report missing tooling if any, update 11C in tasks/todo.md and tasks/phase-11.md, and stop for review. Make zero external inference calls and no remote deployment.
```

**Checkpoint.** A mocked lookup traverses the real UI and validation path. Wrong or unsupported claims stay out of results and recorded examples remain usable.

## 11D. Model adapter and quota

```text
Continue in the Repair Knowledge Assistant repository. Read AGENTS.md, tasks/phase-11.md, the prior checkpoints, the repair-lookup function and tests, and the linked OpenRouter and Supabase docs. Load Ponytail full and Graphify. State a short plan. Implement Phase 11D only.

Implement one OpenRouter Chat Completions adapter for liquid/lfm-3-1.7b:free, pinned to Liquid. Use the plan's strict JSON schema, price ceiling, one 20-second attempt, completion bound and explicit failure handling. Keep reasoning out of user responses. Reject provider answers that fail local validation and disable model or provider fallbacks. Add the server-side OPENROUTER_API_KEY configuration and a disabled-by-default live switch. Do not read, print, or request anyone's credentials for this phase.

Add the Supabase Postgres migration for the service-only atomic reservation RPC. Register at most 30 provider attempts per UTC day and six per minute, and include failed attempts in the counters. Ensure parallel calls cannot overshoot either threshold, and unprivileged database roles cannot use the quota RPC or access its table. Specify the approved HTTP and public invocation configuration. A quota failure, provider 429, no route, timeout, or unavailable database leaves the recorded experience working.

Create the Supabase-backed Space bundle mode. Reuse the manifest verifier and keep the existing ZeroGPU bundle path and runtime available for rollback. The new runtime should start in recorded mode with no model downloads, CUDA packages, or GPU-scheduled events. Verify that the extracted bundle serves the same Gradio interface and reports ready/supabase, and that live examples can work through the mocked Edge Function.

Use stubbed fetch and test credentials to assert the exact outbound payload, zero calls on shared X17, and correct behavior for provider errors. Run deno test for the function, validate the migration and concurrency with the local stack and supabase test db, and run the offline Python, lint, bundle and browser checks. Report any machine prerequisite that prevents a check. Update 11D in tasks/todo.md and tasks/phase-11.md and stop for owner review. Keep the new live switch disabled. Do not deploy or call OpenRouter.
```

**Checkpoint.** The exact model route and failure behavior are tested without an API key. Atomic quota enforcement is verified locally or explicitly pending with the blocker recorded.

## 11E. Hosted verification and publication

```text
Continue in the Repair Knowledge Assistant repository. Read AGENTS.md, tasks/phase-11.md, the 11A through 11D checkpoints, and the actual deployment and test files. Load Ponytail full and Graphify. State a short plan. Work on Phase 11E only.

Before any external mutation or inference, confirm the owner has approved the new OpenRouter and Supabase hosted scope, the update to the existing Hugging Face Space, and any commit or push. Check the AGENTS.md hosting restriction and record any owner-authorized scope update before making a live call. Confirm operator eligibility, the exact Liquid endpoint and its public-use terms, the expected Space and Supabase project, and genuine free hosting. Prefer CPU Basic for the existing Space if the owner confirms it is available at no cost. If it is unavailable, use the current free hardware setting only after confirming the owner approves and the candidate uses no GPU. A required check or approval that is missing is a hosted blocker. Continue local preparation within scope.

With approved project access, apply only the reviewed Supabase migration. Configure OPENROUTER_API_KEY in Supabase and the shared REPAIR_LOOKUP_SECRET in Supabase and Space secrets. Deploy the function to that project and verify the four synthetic cases through its protected endpoint. Preserve the currently deployed Space revision and settings for rollback. After the candidate passes, make the parent-checked release to the existing Hugging Face Space, configure REPAIR_LOOKUP_URL, and verify the same public URL and the new readiness mode. Confirm that the Space bundle contains no provider secrets, model-preload declarations, private files, or evaluation data.

Verify the recorded examples first in a fresh anonymous browser. Submit the four synthetic live cases from the Phase 11 plan through Gradio and record UTC time, exact model ID, inference attempt or deterministic preflight path, visible status, claim count, and source locator. The Legal/Letter probe must succeed through an actual Liquid response and the claim validator. Test service unavailability with the server live switch or a controlled mock rather than draining provider quota. Check at desktop and phone widths. Confirm the recorded mode and the new live lookup work without GPU scheduling. Report any cold start and provider limit as observed.

If live validation is blocked before the cutover, keep the existing Space revision live. If the change fails after cutover, restore the verified revision and settings unless the owner has authorized recorded-only operation. On success, update the README, deployment notes, screenshots, tasks/todo.md and tasks/phase-11.md with the observed hardware, released revision and test results. Retain the Phase 10 history and the original benchmark. Verify the public Space URL and final remote revision. Report exact checks, any skipped items, and the remaining limits. End at the Phase 11 checkpoint.
```

**Checkpoint.** The existing Space URL serves recorded examples independently of the backend. Verified live results name the exact OpenRouter endpoint, and the Space makes no GPU requests for the new inference path.
