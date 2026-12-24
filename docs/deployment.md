# Free deployment review

**Status as of 2026-12-24.** Space revision `fe7428a` is live on free ZeroGPU, and all 33 deployed files match the reviewed archive. It serves recorded examples, live examples through Supabase and OpenRouter, and the original GPU question box. [Public demo](https://hmzysn-repair-knowledge-assistant.hf.space/) · [Published revision](https://huggingface.co/spaces/hmzysn/repair-knowledge-assistant/commit/fe7428ac59225a1c97d630dedd111b5e055646cc) · [Release results](../tasks/phase-11.md#11e--hosted-verification-and-publication) · [Phase 10 GPU results](../tasks/phase-10.md#workspace-interface-update)

## OpenRouter and Supabase plan

**Hardware result.** Hugging Face would not move this Space to CPU Basic without a PRO subscription. ZeroGPU stops an app that has no GPU function, so the model-free Supabase package cannot run on this free account. The released version keeps the GPU question box and adds **Run live**, which does not use the GPU.

Phase 11 keeps the existing **Hugging Face Space** and its [current demo link](https://hmzysn-repair-knowledge-assistant.hf.space/) as the only frontend. **Supabase** handles retrieval and citation checks. **OpenRouter** serves **`liquid/lfm-3-1.7b:free`** for live generation. The GPU question box stays on the Space beside them. [Implementation plan](../tasks/phase-11.md) · [Claude Code prompts](../tasks/phase-11-claude-prompts.md) · [Selected model](https://openrouter.ai/liquid/lfm-3-1.7b:free)

**Provider eligibility.** OpenRouter requires users to be at least 18. Its free NVIDIA Nemotron 3 Nano Omni endpoint is subject to NVIDIA's API trial terms, which limit trial use to internal testing and evaluation. Exclude that endpoint from the public demo. It also lacks `response_format` support, so the API cannot enforce the app's JSON response schema through that parameter. [OpenRouter eligibility](https://openrouter.ai/terms#2-eligibility) · [Model capabilities](https://openrouter.ai/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free) · [NVIDIA trial terms](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf)

The Space's Gradio server sends a reviewed example ID to a Supabase Edge Function. The function resolves the fixed question and printer model, retrieves passages from the approved synthetic corpus, and calls the selected OpenRouter model with those passages. It validates the answer and citation metadata before returning claims and source passages. Liquid may retain prompts for training, so only the fixed synthetic questions and approved excerpts reach the provider. The OpenRouter key lives in Supabase Edge Function secrets. [Supabase function secrets](https://supabase.com/docs/guides/functions/secrets) · [Liquid model disclosure](https://openrouter.ai/liquid/lfm-3-1.7b:free)

The Space opens with recorded examples bundled in the Gradio app. Its server calls the Edge Function over HTTPS with a scoped secret, so the browser only contacts the Space. Free compute may sleep between visits. [Spaces overview](https://huggingface.co/docs/hub/en/spaces-overview) · [Spaces hardware and pricing](https://huggingface.co/docs/hub/en/spaces-gpus)

Start with keyword retrieval and exact model and error-code matching. `./.venv/Scripts/python.exe -m deploy.make_lookup_bundle` exports the approved passages and staged rankings offline. [Export record](../tasks/phase-11.md#11b--reproducible-lookup-data). Dense search is a separate option that would require an embedding model and a compatible index. Benchmark results belong to the evaluated MiniLM, BM25, cross-encoder, and Qwen stack. [Retrieval and answer contract](architecture.md#api-backed-live-examples)

OpenRouter documents a shared allowance of 50 free-model requests per day and 20 per minute for accounts that have purchased no credits. The Supabase function would enforce its own request budget for public visitors and use a free model without paid fallback. On provider quota errors or timeouts, it would report that live lookup is unavailable and offer the labeled recorded examples. Supabase's free invocation quota also applies. [OpenRouter rate limits](https://openrouter.ai/docs/api_reference/limits) · [Supabase invocation pricing](https://supabase.com/docs/guides/functions/pricing)

| Setting | Where | Value |
| --- | --- | --- |
| `REPAIR_MODE` | Space variable | `live` for the released version. `supabase` starts the model-free version, which needs CPU hardware. |
| `REPAIR_SPACE_ID` | Space variable | `hmzysn/repair-knowledge-assistant` |
| `REPAIR_LOOKUP_URL` | Space secret | HTTPS address of the `repair-lookup` function |
| `REPAIR_LOOKUP_SECRET` | Space and Supabase secrets | The same long random value in both places |
| `OPENROUTER_API_KEY` | Supabase secret | The owner's key |
| `REPAIR_LIVE_ENABLED` | Supabase secret | `true` in the released version. Any other value turns live calls off. |

The function is public at the HTTP level with `verify_jwt = false` in `supabase/config.toml`, and it rejects any caller without the shared secret. It sends no CORS headers because browsers never call it. Build the released Space package with `./.venv/Scripts/python.exe -m deploy.make_space_bundle --target zerogpu`. [Local verification](../tasks/phase-11.md#11d--model-adapter-and-shared-quota)

To stop live calls, set `REPAIR_LIVE_ENABLED` to `false` in Supabase. The page then reports that live lookup is unavailable, and recorded examples keep working. To restore the earlier version, publish the files from Space revision `ea27dbb` with `REPAIR_MODE=live`.

## Live verification

The earlier revision `29f036f` returned the Lark 220 X17 definition with its manual citation, asked for a model when X17 was shared, and abstained from the undocumented tray-depth question with zero claims. Revision `299b473` had withheld the Lark X17 definition. [Error-code fix retest](../tasks/phase-10.md#live-retest-of-the-error-code-fix) · [Earlier retest](../tasks/phase-10.md#live-retest-after-quota-reset)

The table records the earlier revision `b96991a0dedc7cd3c0f4474f0188788dde0f8075`. The runtime reported `RUNNING` on `zero-a10g`, and a fresh browser loaded **Live mode · shared ZeroGPU** without signing in. All probes used Dense retrieval. Timings are the displayed pipeline totals and exclude queue and worker setup time.

| Probe | Result | Pipeline total |
| --- | --- | ---: |
| X17 with Lark 220 selected | Returned the saved-destination mismatch. CITE-4 opened the synthetic Lark guide's physical page 2, which supported the answer. CITE-1 opened fictional ticket LARK-06, which documented the desk-move example. CITE-2 and CITE-3 opened related tickets LARK-09 and LARK-07. | 3.078 s |
| Shared X17 with no model selected | Asked which printer model the question concerned. | — |
| Lark 220 depth with trays closed | Failed to abstain. It invented a depth and tray capacity. The cited page and tickets concerned paper-size settings and contained neither value. | 2.660 s |

The earlier revision checked citation IDs and exposed source passages for review. The new revision requires each claim to match a complete sentence in every cited passage after whitespace normalization. A failed match returns `insufficient_evidence` and renders zero claims. [Phase 10 release and retest](../tasks/phase-10.md#abstention-fix-release) · [Frozen Kaggle results](results.md)

## Target and cost

| Check | Decision |
| --- | --- |
| Personal ZeroGPU | Hugging Face permits two free ZeroGPU Gradio Spaces on a personal account in good standing, with verified email and account age greater than 30 days. Owner reported the free option is offered. Recheck the owner, available slot and **ZeroGPU Free** on the final form. [ZeroGPU hosting](https://huggingface.co/docs/hub/en/spaces-zerogpu#using-and-hosting-zerogpu-spaces) |
| CPU Basic and other hardware | CPU Basic has zero hourly hardware cost, and creation of a new CPU Gradio Space requires a paid plan. The documented free personal ZeroGPU exception is the target. Stop if the form asks for billing details, a trial, a paid plan or tokens. [Spaces overview](https://huggingface.co/docs/hub/en/spaces-overview) · [Hardware pricing](https://huggingface.co/docs/hub/en/spaces-gpus) |
| Visitor capacity | Hugging Face currently lists two minutes of included daily compute for anonymous users and five for free accounts. The quota window resets 24 hours after first use. Queue priority and capacity vary. The candidate uses the default 48 GiB allocation and a 60-second function limit. Verify actual timing and quota behavior on the target. [GPU sizing and quota](https://huggingface.co/docs/hub/en/spaces-zerogpu#usage-tiers) |
| Sleep and disk | Free hardware may sleep and a visitor may need to wait for it to wake. Disk files can disappear on stop or restart. The app uses no attached volumes, paid storage, replicas or keep-alive job. The documented CPU Basic sleep interval is 48 hours. Treat ZeroGPU wake and rebuild time as unmeasured. [Sleep](https://huggingface.co/docs/hub/en/spaces-gpus#sleep-time) · [Disk usage](https://huggingface.co/docs/hub/en/spaces-storage) |
| Host runtime | Gradio 6.34.0 and Python 3.12.12 match the published ZeroGPU SDK and Python versions. The host supplies CUDA PyTorch. The notebook's Transformers 4.57.3 requires Hub below 1.0, while Gradio 6.34.0 requires Hub 1.16 or newer. The deployed Space uses Transformers 5.27.1 and a compatible Hub version in a separate runtime. [Gradio release](https://pypi.org/project/gradio/6.34.0/) · [Transformers 4 dependency metadata](https://github.com/huggingface/transformers/blob/v4.57.3/setup.py) · [Transformers 5 dependency metadata](https://github.com/huggingface/transformers/blob/v5.27.1/setup.py) · [ZeroGPU supported versions](https://huggingface.co/docs/hub/en/spaces-zerogpu#supported-versions) |

The pinned [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/8ee93c2720648b8ffbb4942ceed829eb72978c29) have Apache-2.0 licenses. The Space configuration preloads only the pinned safetensors, tokenizer and model configuration files. GPU compatibility, CUDA precision and cold and warm timings still need a real runtime check. The CPU benchmark belongs to its original lock. [Space configuration and model preloading](https://huggingface.co/docs/hub/en/spaces-config-reference)

The observed Free ZeroGPU builder mounts `requirements.txt` by itself and adds the Gradio MCP extra and `spaces==0.52.1`. The generated Space requirements are self-contained and use Pydantic 2.12.5 for that extra. The Windows preview retains its separate tested requirements.

## Exact publication scope

Build the review archive from the project root. The command writes locally and prints the ZIP fingerprint.

```powershell
./.venv/Scripts/python.exe -m deploy.make_space_bundle --output artifacts/phase-10/space-grounded.zip
./.venv/Scripts/python.exe -m zipfile -l artifacts/phase-10/space-grounded.zip
```

| Archive entries | Scope |
| --- | --- |
| `README.md`, `space.py`, `requirements.txt`, `requirements-preview.txt`, `bundle-manifest.json` | Space metadata, startup, dependency pins and exact member hashes. |
| `app.py`, `ui.css`, `configs/default.json`, `notebooks/demo_runtime.py` | Shared Gradio workspace, configuration and reusable text session. |
| `repair_assistant/*.py` and `repair_assistant/prompts/answer_v2.prompt` | Explicit runtime modules and the active prompt selected by [the packer](../deploy/make_space_bundle.py). |
| `data/sources.json`, `data/synthetic/tickets.jsonl`, `data/synthetic/manuals/{lark,mica,wren}.json` | Approved-only manifest and the four original redistributable source files. Source bytes match the frozen source fingerprints. The sanitized manifest omits both public-manual candidates. |
| `tests/fixtures/ocr/label-02.jpg` | Original synthetic Mica label, used only by the loopback fixture. |

The ZIP excludes held-out questions and answer keys, PDFs, indexes, raw run output, machine paths, uploads, credentials, environments and Git metadata. The public app rebuilds Chroma in ephemeral worker storage from the approved corpus. It compares source hashes before indexing. The archived Phase 6 benchmark and Phase 7 notebook retain their original scope. [Source permissions](data_card.md#source-rights-and-provenance)

The Space release uses the reviewed archive and the personal namespace approved for that release. The Space review package leaves the license field unset. A project source license is a separate owner decision. The benchmark write-up and screenshots are portfolio materials outside the Space upload.

## Run the extracted preview

```powershell
Expand-Archive artifacts/phase-10/space-grounded.zip artifacts/phase-10/space-grounded-preview
Set-Location artifacts/phase-10/space-grounded-preview
py -3.11 -m venv .preview
./.preview/Scripts/python.exe -m pip install -r requirements-preview.txt
./.preview/Scripts/python.exe space.py --check
./.preview/Scripts/python.exe space.py
```

Open [the fixture preview](http://127.0.0.1:7860). The same package retains the model-free mode on loopback. The startup guard rejects a live request outside the explicitly configured Space. `/healthz` reports application readiness after integrity validation and live weight initialization, when selected. The first live lookup per worker reconstructs and opens the index. Qwen weights are placed once at startup under ZeroGPU's CUDA emulation. The text event is itself GPU-decorated to let the platform enforce its quota and request deadline. No user request can switch modes or start an unbounded model job. [ZeroGPU model placement](https://huggingface.co/docs/hub/en/spaces-zerogpu#model-loading)

The public configuration processes one event at a time, queues up to four, caps POST bodies at 8 KiB and accepts text questions up to 500 characters. It disables file and proxy serving, multipart uploads, app telemetry, run history and access logs. The public form omits live OCR. Tesseract stays in the verified notebook flow, and the sample-image review stays in the local fixture preview. Sleep and quota messages direct visitors to wait for the Space or the included quota to reset. [Gradio file access](https://gradio.app/guides/file-access)

## After explicit approval

1. Sign in to the approved personal account. Confirm the exact name, public visibility, Gradio SDK and ZeroGPU hardware with a zero-cost summary. Create the Space only after owner approval. Leave storage attachments, replicas, paid tiers and credits unused.
2. Set the non-secret variables `REPAIR_MODE=live` and `REPAIR_SPACE_ID=<approved-personal-handle>/repair-knowledge-assistant`. Upload only the extracted review archive members in one revision, including `bundle-manifest.json`. Review the Space build and startup logs for package, model and health failures. Keep logs private.
3. Open the resulting URL in a fresh browser session. Verify the live label, a dense Lark X17 answer with an authentic page citation, a shared-code clarification, and an unanswerable lookup with no unsupported claim. Record whether it abstains or shows an operational error. Exercise each retrieval selection before reporting support.
4. Record cold start, observed result timings, queue and quota behavior, source scope, deployed revision and any failed checks. Add a live URL to the project README only after observing it. Keep the [local preview](ui.md) and [observed notebook examples](portfolio.md#recorded-notebook-evidence) available regardless of hosting.
