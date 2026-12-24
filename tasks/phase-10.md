# Phase 10 checkpoint

**Updated public workspace running on free ZeroGPU.** Revision `ea27dbb` passed live verification of the cited X17 answer, shared-code clarification, and tray-depth abstention under the owner's included free quota. [Current live results](#workspace-interface-update) · [Live screenshots](../docs/ui.md#live-demo-screenshots)

## Package and evidence

- `artifacts/phase-10/space.zip` is a deterministic review archive. It includes standalone Space metadata, separate runtime and preview requirements, an integrity manifest, the shared Gradio workspace, the text pipeline, the exact four approved synthetic sources, and one original label sample for loopback. It excludes public-manual candidates, held-out cases, logs and generated indexes.
- The Space runtime requires explicit live mode and a matching ZeroGPU Space identity. The Qwen adapter can prepare its pinned weights before the provider forks its GPU worker. Each worker uses the existing notebook session to reconstruct and reopen its own embedded index. The public workspace avoids image uploads. The loopback fixture and private notebook OCR remain available.
- [Deployment review](../docs/deployment.md) records dated official sources, account constraints, publication scope, startup and verification instructions. [Portfolio evidence](../docs/portfolio.md) records the résumé bullet, interview explanation, measured notebook probes and architecture.
- The published CPU benchmark stays tied to its original runtime, corpus and holdout. The deployed Space has different package versions and CUDA device selection. The hosted smoke outcomes are recorded separately.

## Recorded verification

| Command | Outcome |
| --- | --- |
| `./.venv/Scripts/python.exe -m deploy.make_space_bundle` | Built the 32-member review ZIP with SHA-256 `5436eabeaa247520f8cb48e691cf493cdb8f9d8b5a461ec4f210931ad9ebe867`. The regression rebuilt it byte-for-byte, inspected member names and permissions, and rejected modified source and release bytes. A separate scan found zero matching machine paths, private keys or access token patterns. |
| `./.check-deps/phase-10-preview/Scripts/python.exe -m pip install -r deploy/space/requirements-preview.txt --disable-pip-version-check --no-input`, then `-m pip check` | Clean Windows Python 3.11.9 installation of the preview dependencies. No broken requirements. The extracted `space.py --check` returned `Bundle verified (fixture).` |
| `space.py --port <ephemeral-port>` from the extracted ZIP with the clean environment | `/healthz` returned `ready/fixture`. Isolated Chrome displayed the fixture label, the cited X17 answer and the missing-specification abstention. The verification stopped its loopback server. |
| `uv pip compile deploy/space/requirements.txt --python-version 3.12.12 --python-platform x86_64-manylinux_2_28 --only-binary :all: --no-python-downloads --no-header --no-annotate --output-file artifacts/phase-10/linux-resolution.txt` | The initial resolve found that Tokenizers 0.23.1 capped the Hub below 2.0. Tokenizers 0.23.3 resolved with Gradio 6.34.0 and Transformers 5.27.1. The final Linux wheel metadata dry run resolved 140 packages, including Torch 2.13.0 in the allowed range. The resolver warned that it used Python 3.12.10 for build-dependency planning. No dependencies were built in this binary-only run. |
| `$env:REPAIR_UI_BROWSER='chrome'`, then `./.check-deps/ui-env/Scripts/python.exe -m pytest -q --tb=short` | **172 passed, 2 skipped** in 46.37 s. The skips require neural runtime access. The 32 warnings were Gradio queue-reporting deprecations from Pandas. The suite includes the Phase 9 Chrome paths and the new release configuration, worker, scope and transport tests. |
| `./.venv/Scripts/python.exe -m ruff check .`, `./.venv/Scripts/python.exe -m ruff format --check app.py deploy tests/test_space_bundle.py`, and `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | Passed. All six frozen fingerprints matched. |

Graphify queried the local code graph with `query 'DemoSession build_index open_index MiniLMEncoder QwenGenerator CrossEncoderReranker answer_question fixture_backend' --budget 650` and verified the call path in source. After the generator lifecycle change, ran `update src/repair_assistant --no-cluster`, `cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz`, and `diagnose multigraph --graph graphify-out/graph.json` from the project's Graphify interpreter. The report has 321 nodes, 763 edges and 12 communities. Diagnostics found zero missing or dangling endpoints and 51 collapsed relation variants. The binary reports a version mismatch with the installed skill. The graph and test tooling are outside the release archive.

## Public verification

The [public Space repository](https://huggingface.co/spaces/hmzysn/repair-knowledge-assistant) was created as public Gradio on **ZeroGPU Free**. The owner authorized the CLI as `hmzysn`. An authenticated SDK check confirmed requested hardware `zero-a10g`, public visibility and both live runtime variables. The upload checked all 32 archive members against their manifest, then submitted one revision based on the initial commit. The Hub returned revision `f14b12b71f8194c7f297e005cc864494a9b1a104`. The reviewed bundle retained SHA-256 `5436eabeaa247520f8cb48e691cf493cdb8f9d8b5a461ec4f210931ad9ebe867`.

Revision `f14b12b` reported `BUILD_ERROR` because the builder mounted only the top-level requirements file. Its build command also pinned `spaces==0.52.1` and installed Gradio with the MCP extra. The generated requirements were flattened and the Space-specific Pydantic pin set to 2.12.5. The revised Linux metadata dry run resolved 150 packages with those exact builder extras. Ruff passed and the Windows core suite recorded 167 passed and seven optional or hosted skips. The packaging-only ZIP has SHA-256 `0238c90407f6becfc175f179a3e7dffb43c5fcb30305aaf8bd9cb6100a065ccf`. A byte comparison against the reviewed ZIP confirmed only `requirements.txt` and `bundle-manifest.json` changed. Both were applied in revision `b96991a0dedc7cd3c0f4474f0188788dde0f8075` on free ZeroGPU.

The SDK subsequently reported `RUNNING` with active and requested hardware `zero-a10g` at that revision. In a fresh anonymous browser, the [live app](https://hmzysn-repair-knowledge-assistant.hf.space/) answered Lark 220 X17 in Dense mode. CITE-4 opened the synthetic manual on physical page 2, and CITE-1 through CITE-3 opened tickets LARK-06, LARK-09 and LARK-07. The pipeline reported 3,077.5 ms. An unspecified-model X17 query asked which printer model the reader meant.

The missing-specification probe acquired a GPU and completed in 2,659.9 ms. It returned invented depth and capacity figures with citations to page 1 and tickets LARK-03 and LARK-01. Expanding the passages showed they concerned paper size and contained neither figure. Citation navigation and live inference passed. Reliable abstention remains unverified. The original measured benchmark and generation behavior were left intact. [Live verification and limitations](../docs/deployment.md#live-verification)

## Abstention fix

The local candidate uses `answer_v2`. After JSON and citation validation, the shared answer pipeline requires each claim to match a complete body sentence in every passage it cites, ignoring whitespace differences. If any claim fails, the pipeline returns `insufficient_evidence` with reason `unsupported_claim` and no displayed claims. Model clarification uses the app's fixed question. The Space, notebook and CLI use the same check.

The offline regression used the three cited synthetic passages from the failed live probe and a fixed reply containing invented dimensions and capacity. Before the fix it reproduced `answered` with all three IDs valid. With the fix it returned the new abstention status. The tests also exercise a partially grounded reply, a quote cited to the wrong passage, a sentence fragment, chunk metadata, and a supported X17 answer with expandable sources.

The punctuation-based sentence check is intentionally conservative. It can reject supported paraphrases, answers requiring synthesis, and sentences at evidence-window boundaries. The model still selects which sentences address a question, so even a verified quotation can be irrelevant. The frozen `answer_v1` benchmark and its measurements remain historical.

| Offline command | Outcome |
| --- | --- |
| `./.venv/Scripts/python.exe -m pytest -q tests/test_pipeline.py -k tray_depth --tb=short` | Reproduced the failure before the implementation with three valid citation IDs and an `answered` result. |
| `./.venv/Scripts/python.exe -m pytest -q tests/test_pipeline.py tests/test_generation.py tests/test_ui.py --tb=short` | 68 passed after the fix. |
| `./.venv/Scripts/python.exe -m pytest -q --tb=short` | 175 passed, seven skips for optional UI and hosted runtimes. |
| `./.check-deps/ui-env/Scripts/python.exe -m pytest -q --tb=short -o faulthandler_timeout=45` with `REPAIR_UI_BROWSER=chrome` | **180 passed, two hosted skips** in 29.10 s. The Chrome test confirmed a valid-citation hallucination renders insufficient evidence and zero claims. Gradio queue reporting emitted 34 Pandas deprecation warnings. |
| `./.venv/Scripts/python.exe -m ruff check .` and `./.venv/Scripts/python.exe -m ruff format --check app.py deploy src/repair_assistant/ui.py tests/test_ui.py tests/test_ui_browser.py tests/test_space_bundle.py` | Passed. The initial format check flagged a long browser assertion, which was reformatted. |
| `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | Passed with all six frozen fingerprints verified. |
| `./.venv/Scripts/python.exe -m deploy.make_space_bundle --output artifacts/phase-10/space-grounded.zip` | Built a 32-member review ZIP with SHA-256 `6c1273a2ec873ba583527660b3acf6ec83d12a44f30e3e21a4cd45f2fb3bfeca`. Compared with the published archive, it replaces the prompt and changes generation, validation, fixture replies and the manifest. Source and dependency bytes match the published archive. |
| `./.check-deps/phase-10-preview/Scripts/python.exe -m pip check` and `space.py --check` from the extracted review ZIP using that interpreter | Dependencies passed and startup printed `Bundle verified (fixture).` The extracted app's fixture lookup rendered the cited X17 answer, model clarification and missing-specification abstention. |

The pytest runs set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. The Chrome run also set `GRADIO_ANALYTICS_ENABLED=False` and used local loopback access. The initial sandboxed UI suite stalled in Windows `socketpair` during Gradio startup and was stopped. The first loopback run reached Chrome and found the N24 text in both the displayed claim and its evidence panel. Scoping the browser assertion to the displayed claim resolved the failure.

Graphify queried the existing project graph with `query 'answer claim citation evidence parse prompt' --budget 1400`. The incremental refresh used the Graphify interpreter recorded in `graphify-out/.graphify_python` and ran `update src/repair_assistant --no-cluster` with `GRAPHIFY_OUT` and `XDG_CONFIG_HOME` set to the absolute local `graphify-out` directory for the process. The first attempt hit a sandbox denial on the global Git ignore file. A retry wrote to the tool's default output under the source directory. The final run used the original graph and re-extracted three changed modules plus dependencies across 19 scanned Python files. Ran `cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz`, `diagnose multigraph --graph graphify-out/graph.json` and `query 'quotable sentences answer question' --budget 450`. The refreshed report has 324 nodes, 768 edges and 14 communities, with zero missing or dangling endpoints and 50 collapsed relation variants. The binary is 0.9.131 and the installed skill is 0.9.112.

## Abstention fix release

The owner approved publishing `space-grounded.zip` to the existing public Space. The authenticated Hugging Face SDK verified account `hmzysn`, the live-mode variables, active and requested hardware `zero-a10g`, the approved archive SHA-256 and its 32 member hashes. It submitted the changed archive members and removed the superseded prompt in one parent-checked commit on `main`. The Hugging Face revision is [299b473](https://huggingface.co/spaces/hmzysn/repair-knowledge-assistant/commit/299b473d5f5212acea5184c439921a1ac5313d4d). The repository file list matches the 32 reviewed members plus the Hub's `.gitattributes`. The release used the existing free ZeroGPU allocation. [Hugging Face ZeroGPU hosting](https://huggingface.co/docs/hub/en/spaces-zerogpu#using-and-hosting-zerogpu-spaces)

`HfApi.create_commit` used parent `b96991a0dedc7cd3c0f4474f0188788dde0f8075`. An anonymous `HfApi.list_repo_tree` check at the new revision matched all 32 remote object hashes to the corresponding archive bytes. The SDK reported `RUNNING` at 13:10 UTC on 2026-12-21. A fresh headless Chrome session driven by Playwright loaded the public form and received HTTP 200 and `{"status":"ready","mode":"live"}` from `/healthz`.

### Live probes on the published fix

Each probe used Dense retrieval and the app's visible example and **Look up** controls in the same anonymous Chrome session. Each initial request reached the 110-second browser wait limit while the result panel still displayed **Answer & evidence**.

| Probe | Model | Observed result |
| --- | --- | --- |
| What does X17 mean? | Lark 220 | No answer or citations displayed. The diagnostic retry captured the ZeroGPU runs-limit message. |
| What does X17 mean? | Unspecified | No model clarification displayed. |
| How deep is the Lark 220 with its trays closed? | Lark 220 | No answer or abstention displayed. |

The diagnostic retry at 13:16 UTC showed HTTP 200 from Gradio's queue endpoints followed by the visible Hugging Face error **You have exceeded your ZeroGPU runs limit**. The browser run was stopped after observing that limit. The three live outcomes and pipeline timings remain unverified. The offline abstention regression and the historical benchmark results retain their recorded scope.

The device-local follow-up ran on 2026-12-22, more than 24 hours after the last observed limit message. [Hugging Face daily quota](https://huggingface.co/docs/hub/en/spaces-zerogpu#usage-tiers)

### Live retest after quota reset

On 2026-12-22, the Hub returned revision `299b473d5f5212acea5184c439921a1ac5313d4d`, stage `RUNNING`, and active and requested hardware `zero-a10g`. An anonymous Chrome session verified live readiness through `/healthz` and submitted the three Dense probes through the visible **Look up** controls. Claim counts come from the rendered `#answer .claim` elements. Pipeline totals exclude browser and queue time.

| Probe | Model | Time (UTC) | Result | Displayed claims | Pipeline total |
| --- | --- | --- | --- | ---: | ---: |
| How deep is the Lark 220 with its trays closed? | Lark 220 | 13:24:18 | **Insufficient evidence.** The app said the cited passages did not directly support the generated answer. | 0 | 4,275.5 ms |
| What does X17 mean? | Lark 220 | 13:24:22 | **Insufficient evidence.** The app gave the same support warning and displayed no citations. This is a false abstention because the Lark guide explains X17. | 0 | 1,348.6 ms |
| What does X17 mean? | Unspecified | 13:24:25 | **Clarification needed.** The app asked “Which printer model is this for?” | 0 | 0.3 ms |

The tray-depth result confirms the abstention fix for this live probe. The Lark X17 result shows that the same release can withhold an answer even when the corpus contains relevant evidence. These three observations are separate from the frozen Kaggle benchmark.

### Local fix for false abstention

The public X17 retest displayed the message issued when at least one generated claim failed to match a complete sentence in every cited passage. The app does not expose the raw draft, so the specific wording or citation responsible is unknown.

When that check rejects a draft for a bare “What does [code] mean?” or “What does error code [code] mean?” question, the local candidate looks for a unique complete definition in the prompt's approved synthetic manual passages for the selected model and exact code. It returns only the manual's sentence and its verified citation, with reason `manual_code_definition`. Missing, conflicting, or unsafe definitions leave the reply withheld. The fallback handles this narrow lookup pattern. It depends on the manual passage reaching the prompt.

| Command | Outcome |
| --- | --- |
| `./.venv/Scripts/python.exe -m pytest -q tests/test_pipeline.py tests/test_ui.py tests/test_space_bundle.py --tb=short` | 64 passed and one optional UI skip. The recovery discarded a paraphrase with valid citation IDs and an invented capacity, then returned only the Lark page 2 definition. Separate cases verified abstention for absent, conflicting, or unsafe manual definitions. |
| `./.check-deps/ui-env/Scripts/python.exe -m pytest -q --tb=short -o faulthandler_timeout=45` | 184 passed and two hosted skips in 39.84 s. With `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `GRADIO_ANALYTICS_ENABLED=False`, and `REPAIR_UI_BROWSER=chrome`, the browser test opened the recovered manual citation and verified the tray-depth result displayed zero claims. Gradio emitted 38 queue-reporting deprecation warnings. |
| `./.venv/Scripts/python.exe -m ruff check .`, `./.venv/Scripts/python.exe -m ruff format --check tests/test_ui.py tests/test_ui_browser.py`, and `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | Passed. The initial format check flagged one argument list, which was reformatted. All six data fingerprints matched. |
| `./.venv/Scripts/python.exe -m deploy.make_space_bundle --output artifacts/phase-10/space-code-definition.zip` | Built and checked the 32-member archive with SHA-256 `ba11b3bc776d144207f59644a41b85c7ce28319660b449e5208d526ae4d12b31`. The published archive comparison found changes only in `repair_assistant/pipeline.py` and `bundle-manifest.json`. Running `space.py --check` from the extracted ZIP with the preview environment returned `Bundle verified (fixture).` |

Graphify queried `answer question quotable sentences prepare prompt ranked hits` at budget 900. The existing graph was refreshed with `update src/repair_assistant --no-cluster` and `cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz`. The report contains 325 nodes, 769 edges and 14 communities. `diagnose multigraph --graph graphify-out/graph.json` found no missing or dangling endpoints and 51 relation-variant groups. The installed skill and binary still report a version mismatch.

The owner approved pushing the source changes to GitHub as [commit `4603a04`](https://github.com/hamzyas53/repair-knowledge-assistant/commit/4603a04e8600e65b7c0d82916f8c2410b4ae2d81) and subsequently approved deploying the reviewed candidate and capturing screenshots.

### Deployment of the error-code fix

On 2026-12-22, the authenticated Hub SDK verified the `hmzysn` owner, live-mode variables, active and requested `zero-a10g` hardware, and the expected parent revision `299b473`. One parent-checked commit uploaded the two changed members of the reviewed archive. An object-hash comparison verified all 32 tracked archive members at [revision `29f036f`](https://huggingface.co/spaces/hmzysn/repair-knowledge-assistant/commit/29f036f85b848d0be614c15c5b7a1c6783312b94).

`./.check-deps/ui-env/Scripts/python.exe artifacts/phase-10/capture-live-29f036f.py` verified the deployed revision at `RUNNING`, free ZeroGPU hardware, the live mode label, and `/healthz` readiness. The provider rejected the first X17 submission with “You have exceeded your ZeroGPU runs limit.” The browser run stopped at that point. All three functional probes and the two live screenshots await the next free quota window.

The offline release check ran `./.venv/Scripts/python.exe -m pytest -q tests/test_pipeline.py tests/test_ui.py tests/test_space_bundle.py --tb=short` with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. It passed 64 tests with one optional UI skip. `./.venv/Scripts/python.exe -m ruff check .` passed. The code graph remains current from the candidate checks.

### Live retest of the error-code fix

On December 23, 2026, `./.check-deps/ui-env/Scripts/python.exe artifacts/phase-10/capture-live-29f036f.py` confirmed revision `29f036f85b848d0be614c15c5b7a1c6783312b94`, live readiness, and active and requested `zero-a10g` hardware. The script used the public Gradio controls in isolated anonymous Chrome with Dense retrieval. Claim counts come from the rendered result. Pipeline totals exclude queue and browser time.

| Probe | Model | Time (UTC) | Result | Claims | Pipeline total |
| --- | --- | --- | --- | ---: | ---: |
| What does X17 mean? | Lark 220 | 13:37:21 | **Answered.** The saved destination address differs from the current printer address. CITE-4 opened page 2 of the synthetic Lark guide. | 1 | 2,723.0 ms |
| How deep is the Lark 220 with its trays closed? | Lark 220 | 13:37:30 | **Insufficient evidence.** The app said the cited passages did not directly support the generated answer. | 0 | 3,283.3 ms |
| What does X17 mean? | Unspecified | 13:37:37 | **Clarification needed.** The app asked “Which printer model is this for?” | 0 | 0.6 ms |

The two published screenshots show the expanded X17 citation and the tray-depth abstention. Windows offline checks reran the same targeted pytest command with the offline flags and passed 64 tests with one optional UI skip. Ruff passed, and `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` verified all six data fingerprints. [Live screenshots](../docs/ui.md#live-demo-screenshots)

## Workspace interface update

The Gradio workspace uses a dark blue-gray palette, a shared content width, and responsive question and evidence panels. It shows a short source guide while the answer panel is empty and keeps the cited passage, model clarification, and abstention easy to reach. The mobile answer link moves focus to the result heading. The palette comes from Design Taste's software deal. System fonts keep the offline preview self-contained. Brief entrance and result transitions respect reduced-motion settings.

| Command | Outcome |
| --- | --- |
| `./.check-deps/ui-env/Scripts/python.exe -m pytest -q --tb=short -o faulthandler_timeout=45` | 184 passed, two hosted skips in 39.22 s, and 38 Gradio/Pandas deprecation warnings. Set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `GRADIO_ANALYTICS_ENABLED=False`, and `REPAIR_UI_BROWSER=chrome`. Early Chrome runs exposed a generic CSS selector collision and an assertion that tried to navigate before Gradio finished mounting. The release run passed after those fixes. |
| `./.venv/Scripts/python.exe -m ruff check .` and `./.venv/Scripts/python.exe -m ruff format --check app.py src/repair_assistant/ui.py tests/test_ui_browser.py` | Passed. |
| `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | All six frozen data fingerprints matched. |
| `./.venv/Scripts/python.exe -m deploy.make_space_bundle --output artifacts/phase-10/space-interface.zip` | Built the 32-member archive with SHA-256 `738659b61db36772c3d23562f0deaddf969ddc76ee2f0de6801aeca3bcabea7c`. Running `space.py --check` from the extracted archive with the Phase 10 preview interpreter returned `Bundle verified (fixture).` |

Graphify queried `UIService lookup render_answer evidence_details fixture_backend` at budget 950. The structural refresh ran `update src/repair_assistant --no-cluster`, `cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz`, and `diagnose multigraph --graph graphify-out/graph.json` with the dedicated Graphify interpreter. The graph has 325 nodes, 766 edges and 14 communities. Diagnostics found zero missing or dangling endpoints and 48 collapsed relation variants. The installed skill and binary report a version mismatch.

### Design review

The Design Taste software deal supplied the blue-black and cornflower palette. The workspace uses system sans-serif and monospace fonts, the live lookup form and result panel, a subtle blue background, and a single brief entrance. The scrolling scene, separate marketing sections, and WebGL art were omitted to keep the working form and its variable-height evidence together. Copy uses short instructions and the names of the actual controls and sources. The application has no sample imagery or assumed facts.

The final gate reported **`GATE: OPEN 17 (rounds used up)`**. Its remaining findings concern fixed section heights and headings, Gradio's generated wrappers, the status note's right-hand placement, unequal form and result heights, the nested source guide, an accordion scroll-container measurement, the framework checkbox/radio focus rule, and the absent scrolling moment. The gate accepted four waivers. The sample buttons fill fields, the textarea's visible focus outline renders on its wrapper, and the heading and introduction align with the form card rather than the parent Gradio wrapper. The checkbox/radio waiver did not match the reported selector. Neither control type appears in the workspace.

With the fixture server on `http://127.0.0.1:7865/`, the kit's `gate.mjs` checked 1440 and 390 px, including the 320 px overflow walk. `assets/layout/check.mjs --sizes 1440x900,1024x768,820x1180,768x1024,390x844` reported six desktop left-edge findings against the outer Gradio wrapper and none at the three narrower viewports. `scripts/copy-lint.mjs .taste-skill/gate/consistency/rendered.html --kind software` reported zero failures and zero warnings. The gate's separate copy checks warned about action wording and copy length. `scripts/perf.mjs` reported zero failures and three warnings for parsed Gradio JavaScript at both widths and a mobile layout shift of 0.163. Focus order, answer navigation, and page overflow were also checked through the application in Chrome.

### Publication and final ZeroGPU test

The interface source was pushed to GitHub `main` at [commit `e80757e`](https://github.com/hamzyas53/repair-knowledge-assistant/commit/e80757eb54afabfd1fcb3490f068148a58e4cdc0). The Hub SDK verified the free owner account, live-mode variables, and active and requested `zero-a10g` hardware. A parent-checked commit updated `app.py`, `ui.css`, `repair_assistant/ui.py`, and `bundle-manifest.json`. The resulting [revision `ea27dbb`](https://huggingface.co/spaces/hmzysn/repair-knowledge-assistant/commit/ea27dbb8ae1b29803fc60c84f9e6671adc6844db) matched all 32 reviewed archive files by object hash.

On December 23, 2026, `./.check-deps/ui-env/Scripts/python.exe artifacts/phase-10/capture-live-interface.py ea27dbb8ae1b29803fc60c84f9e6671adc6844db` observed `RUNNING`, verified `/healthz` returned `ready/live`, and loaded the revised interface at desktop and phone widths. Hugging Face rejected the first anonymous lookup with “You have exceeded your ZeroGPU runs limit.” The second run used `REPAIR_ZERO_GPU_ACCOUNT=owner` and Hugging Face's documented Space authentication to charge the owner's included free quota. The browser submitted the three samples via **Look up** in Dense mode. [Hugging Face Space authentication and ZeroGPU quotas](https://huggingface.co/docs/hub/en/spaces-api-endpoints)

| Probe | Model | UTC | Result | Claims | Pipeline total |
| --- | --- | --- | --- | ---: | ---: |
| X17 definition | Lark 220 | 20:43:58 | **Answered.** CITE-4 opened physical page 2 of the synthetic manual. | 1 | 2,312.5 ms |
| Tray depth with trays closed | Lark 220 | 20:44:11 | **Insufficient evidence.** The retrieved passages did not support the generated answer. | 0 | 2,914.3 ms |
| Shared X17 | Unspecified | 20:44:19 | **Clarification needed.** The app asked which printer model the question meant. | 0 | 0.6 ms |

Totals come from the app's stage timings and exclude GPU queue and browser time. The X17 and tray-depth screenshots show Hugging Face's GPU acquisition notification. The frozen notebook evaluation remains the source for benchmark metrics. [Live screenshots](../docs/ui.md#live-demo-screenshots)

## Proposed OpenRouter and Supabase deployment

The next deployment would move live model calls to OpenRouter and put retrieval, citation validation, and the model key behind a Supabase Edge Function. The existing Hugging Face Space stays the frontend at its current link. Use keyword retrieval for the first version and keep recorded examples available when live inference is unavailable. [Deployment plan and acceptance checks](../docs/deployment.md#openrouter-and-supabase-plan)

This checkpoint documents the proposal. The deployed ZeroGPU revision and the results above describe the current live service. Implementation, free hosting eligibility, and live verification of the replacement are pending.

Phase 11 keeps the existing Space as the frontend and selects the Liquid LFM3-1.7B Free route for live examples. The recorded results above remain the Phase 10 release evidence. [Phase 11 plan](phase-11.md) · [Claude Code prompts](phase-11-claude-prompts.md)

The free NVIDIA Nemotron 3 Nano Omni endpoint was reviewed through the published documentation. OpenRouter's age requirement and NVIDIA's internal-evaluation trial terms make this endpoint unsuitable for the planned public deployment. This review made no inference requests. [Provider eligibility and model review](../docs/deployment.md#openrouter-and-supabase-plan)

Offline checks passed. With `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, `./.venv/Scripts/python.exe -m pytest -q --tb=short` reported 179 passed and seven skips for the optional UI and hosted runtimes. `./.venv/Scripts/python.exe -m ruff check .`, `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data`, and `git diff --check` passed. The data validator matched all six fingerprints, and all four new local Markdown links resolved.

The structural Graphify query `Generator UIService answer_question BM25Index MiniLMEncoder CrossEncoderReranker render_answer` at budget 750 located the current retrieval and answer components. The graph still covers the same Python source because this update changes Markdown only.
