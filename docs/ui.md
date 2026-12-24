# Web workspace

The Gradio workspace puts question entry and answer evidence side by side at desktop widths. It stacks them on narrow screens. Examples fill the form. **Look up** runs the selected request and **Clear** resets the form and result. **Unspecified** lets the pipeline ask for a printer model when a shared code needs clarification.

## Start locally

From the project root in PowerShell with Python 3.11:

```powershell
py -3.11 -m venv .check-deps/ui-env
./.check-deps/ui-env/Scripts/python.exe -m pip install -c requirements-ui-win-py311.lock -e '.[ui]'
./.check-deps/ui-env/Scripts/python.exe app.py
```

Open [the workspace on loopback](http://127.0.0.1:7860). Stop the app with Ctrl+C. Use `app.py --port 7861` if 7860 is occupied. The UI extra is separate from core/dev and the Phase 7 notebook lock. Phase 9 pinned Gradio 6.34.0 and recorded the resolved Windows x64 Python 3.11 environment. [Gradio release](https://pypi.org/project/gradio/6.34.0/) · [Blocks documentation](https://gradio.app/docs/gradio/blocks)

| Mode | What executes |
| --- | --- |
| **Fixture preview** (default) | Fixed retrieval hits and reply JSON for the listed examples and the built-in Mica label. The existing pipeline prepares the context, verifies the citations and returns its typed answer contract. The strategy is passed through to the contract. Use the notebook to compare actual rankings. |
| **Live mode** (`app.py --mode live`) | The workspace uses the same result contract with the Phase 7 notebook session as its backend. The backend checks the Kaggle notebook context before lazily constructing the CPU session. A Windows lookup shows a hosted-runtime error. Phase 9 has no hosted web endpoint. |

The Phase 7 notebook remains the inference and reproducibility entry point. Run it in an eligible private Kaggle CPU session with the approved bundle and archived environment. The Phase 6 benchmark is the frozen holdout result. The web UI shows no benchmark scores. [Notebook startup](../README.md#run-in-a-free-private-kaggle-notebook) · [Frozen evaluation](results.md)

## Recorded examples

The **Recorded examples** buttons show three results saved from the live demo on December 23, 2026: a cited X17 answer, a model clarification, and an unsupported tray-depth question. They run no model and work in every launch mode, even while a live lookup is waiting. Each result names its question, model, capture time, and Space revision. **Example questions** only fill the form for a new lookup. [Phase 11A record](../tasks/phase-11.md#11a--recorded-frontend)

## Live examples

**Run live** sends the ID of one fixed example from the Gradio server to the lookup service. It appears only when `REPAIR_LOOKUP_URL` and `REPAIR_LOOKUP_SECRET` are both set. If the service fails or reaches its limit, the panel says so and the recorded examples keep working. The free model is sometimes rate-limited by its provider, so a second try may be needed. The public demo offers this beside the GPU question box. [Release results](../tasks/phase-11.md#11e--hosted-verification-and-publication)

## Use the evidence

- Each claim carries the citation IDs checked against that query's prompt context. Open each supporting row for the source title, physical page or ticket ID and passage. Synthetic manuals and fictional tickets are labeled.
- Public links require approved source metadata and safe HTTPS page links. The physical page stays visible if a PDF viewer ignores the link fragment. Passage text respects the manifest's redistribution decision. Current approved sources are all fictional. [Source rights](data_card.md#source-rights-and-provenance)
- In the local `answer_v2` workspace, each displayed claim quotes a complete sentence from every cited passage. If a claim fails that check, the workspace shows insufficient evidence and withholds all claims. Open the cited passage to check how a quote answers your question.
- The live view reads stage timings and ordered evidence from the actual result. The fixture preview omits timing and rank displays.

## Read a synthetic label

In fixture mode, open **Read a synthetic label** and select **Read sample label**. The app validates the checked-in JPEG and supplies fixed OCR words for Mica 410 and N24. Review or edit both fields, then select **Confirm model and code & look up**. That action generates a normal text question through the Phase 8 confirmation contract.

Live mode can read an original synthetic PNG or JPEG with the Phase 8 validation and Tesseract adapter. It limits images to 5 MiB and 12 megapixels. The browser passes image bytes in the bounded request, clears the file chooser, and discards the filename. The server disables the multipart upload route and does not write images or log their contents. Keep files and questions free of private tickets, serial numbers and customer information. Live OCR in this interface is pending hosted verification. [Phase 8 OCR results and limitations](image_evaluation.md)

## Design and operating limits

The question and evidence sit side by side on wide screens and stack on narrower screens. **Skip to lookup** takes keyboard users to the question panel. **Go to answer** moves focus to the result heading on narrow screens. The answer panel displays a named status and identifies manual citations by physical page and service tickets by ticket ID. Expand an evidence row to read the cited passage.

The text boundary is 500 characters. The local server binds to loopback, allows four queued events and processes one workspace request at a time. Remote sharing, request access logs, Gradio analytics and run history are disabled. The hosted adapter returns after a 180-second deadline. A timed-out model call can finish in the background, and the adapter rejects overlapping model calls until it finishes.

## Live demo screenshots

**Run live through Supabase and OpenRouter.** Captured on the public page in anonymous Chrome on December 24, 2026. The answer quotes page 1 of the synthetic Lark guide. [Revision `fe7428a`](https://huggingface.co/spaces/hmzysn/repair-knowledge-assistant/commit/fe7428ac59225a1c97d630dedd111b5e055646cc)

![Public demo with a live Legal and Letter answer and its expanded page 1 citation](screenshots/live-openrouter-answer.png)

**Recorded example on a phone.** The saved X17 answer names its capture time and revision.

![Public demo at 390 pixels wide with the recorded X17 answer and expanded page 2 citation](screenshots/recorded-phone.png)

**GPU question box.** The next two images show the earlier Phase 10 page.

Captured in Chrome on December 23, 2026 with Dense retrieval and the owner's included free ZeroGPU allowance. Hugging Face's notification confirms that the Space acquired a GPU. [Revision `ea27dbb`](https://huggingface.co/spaces/hmzysn/repair-knowledge-assistant/commit/ea27dbb8ae1b29803fc60c84f9e6671adc6844db) · [Live retest](../tasks/phase-10.md#workspace-interface-update)

**Lark 220 X17.** The answer quotes the saved-destination address mismatch. The expanded citation shows page 2 of the synthetic Lark guide.

![Live X17 answer and expanded page 2 citation from the synthetic Lark 220 guide](screenshots/live-x17-citation.png)

**Undocumented tray depth.** The app reports insufficient evidence and displays zero claims.

![Live Lark 220 tray-depth query showing insufficient evidence and stage timings](screenshots/live-tray-depth.png)

## Fixture screenshots

Captured in the running Windows application with Chrome. The desktop image shows the fixed X17 example after lookup. The phone image shows the question controls before lookup.

![Fixture preview on desktop with a cited answer and the expanded Lark manual passage](screenshots/fixture-desktop.png)

![Fixture preview at mobile width showing the question fields and lookup button](screenshots/fixture-mobile.png)

## Reproduce the browser checks

```powershell
./.check-deps/deno/deno.exe test --no-remote supabase/functions/repair-lookup
./.check-deps/ui-env/Scripts/python.exe -m pip install -c requirements-ui-win-py311.lock -e '.[dev,ui,ui-test]'
$env:REPAIR_UI_BROWSER = 'chrome'
$env:REPAIR_UI_SCREENSHOTS = 'docs/screenshots'
./.check-deps/ui-env/Scripts/python.exe -m pytest tests/test_ui_browser.py -q
```

The first command and the live example check need [Deno](https://docs.deno.com/runtime/getting_started/installation/) on PATH or in `.check-deps/deno`. Use a locally installed Chromium channel such as Chrome or Edge (`msedge`). Playwright opens an isolated browser profile. Omit `REPAIR_UI_SCREENSHOTS` to run the assertions without writing images. The browser checks cover keyboard focus, the mobile answer link, overflow and primary target sizes at 320–1440 px, evidence disclosure, and injected OCR and generator failures. [Phase 10 verification](../tasks/phase-10.md#workspace-interface-update)
