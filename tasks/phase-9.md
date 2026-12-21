# Phase 9 checkpoint

The owner accepted Phase 7 before implementation. Phase 8's hosted OCR and notebook confirmation checks were already complete. Phase 6 remains the frozen benchmark and Phase 7 remains the reproducibility notebook. The UI imports the same answer contract and hosted notebook model session. It introduces no retrieval, prompt, generation or benchmark settings.

## Deliverables

- [Web workspace](../app.py) and [stylesheet](../ui.css) provide a loopback-only Gradio Blocks app. The default fixture preview uses fixed hits and reply JSON for three examples and the Mica label. The existing pipeline verifies claims and citation IDs. Live mode uses the notebook session and requires eligible hosted compute.
- [UI adapter](../src/repair_assistant/ui.py) handles validation, distinct result states, citation checks and display. It checks source metadata before displaying links or evidence. Fictional tickets and synthetic manuals have explicit labels. The app shows stage timings and ranked evidence from live execution only.
- OCR reuses the Phase 8 validator and requires a separate **Confirm model and code & look up** action. The upload is memory-only, and the local preview reads a fixed sample. The browser test injects OCR words after exercising real image validation.
- The `ui` and `ui-test` extras and [Windows lock](../requirements-ui-win-py311.lock) keep installation separate from core/dev and the pinned notebook packages. [UI guide and fixture screenshots](../docs/ui.md)

## Verification

| Command | Observed result |
| --- | --- |
| `./.check-deps/ui-env/Scripts/python.exe -m pip install -e '.[dev,ui,ui-test]' --disable-pip-version-check --no-input` | Installed the editable project and the UI/test extras in the Python 3.11.9 test environment. Direct network access inside the sandbox returned WinError 10013. The approved install from PyPI succeeded. |
| `$env:REPAIR_UI_BROWSER='chrome'`, `$env:REPAIR_UI_SCREENSHOTS='docs/screenshots'`, then `./.check-deps/ui-env/Scripts/python.exe -m pytest -q --tb=short` | **164 passed, 2 skipped** in 39.92 seconds. The two skips require eligible hosted retrieval and reranking. Windows Chrome verified keyboard focus and submit, distinct answer states, strategy selection, expandable citations, rejection of a fake citation, sanitized runtime errors, in-memory image validation and explicit confirmation. The fixture page made only loopback HTTP requests. Gradio emitted 32 Pandas deprecation warnings from its queue reporting. |
| `./.check-deps/ui-env/Scripts/python.exe app.py --port <ephemeral-port>` | The startup probe fetched the real entry point through loopback and printed `app.py fixture launch: HTTP 200 on loopback`. It stopped the test process after the response. |
| `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | All six frozen fingerprints matched. The validator counted 60 fictional tickets, 12 manual pages, and the original 12 dev and 36 holdout questions. |
| `./.venv/Scripts/python.exe -m ruff check .` and `./.venv/Scripts/python.exe -m ruff format --check app.py src/repair_assistant/ui.py tests/test_ui.py tests/test_ui_browser.py` | Lint and formatting passed for the checked scope. |
| `./.check-deps/ui-env/Scripts/python.exe -m pip check` | No broken requirements. |

The first browser run exposed a strategy dropdown that relied on Gradio's inferred interactivity. Explicit interactivity fixed selection. Screenshot review also exposed a narrow auto-generated form wrapper. The selector grid now applies to that wrapper and hides an unfocused open menu.

## Graphify

The graph tool remains separate from the app environment. The shim failed to canonicalize its script path. The Graphify virtual environment's `python -m graphify` command worked with `GRAPHIFY_OUT` pointed at the existing output. The initial query was `query 'answer_question resolve_model preflight AnswerResult Citation build_corpus HostedGenerator run_tesseract' --budget 650`. Source inspection confirmed the links into the pipeline, citation resolver and Phase 8 Tesseract adapter.

The incremental command was `update src/repair_assistant --no-cluster` with process-local `core.excludesFile=.git/info/exclude`. It scanned only the existing Python source scope, extracted the changed UI adapter and skipped the unsupported prompt file. The follow-up commands were `cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz` and `diagnose multigraph --graph graphify-out/graph.json`. The current report has 320 nodes, 762 edges and 12 communities. The diagnostic found zero missing or dangling endpoints and 51 relation variants collapsed into shared endpoint pairs. Output stays Git-ignored.

## Pending and next checkpoint

- Hosted validation of the web adapter, including actual neural inference and OCR, is pending. The Phase 7 and 8 notebook runs establish the underlying pipeline and OCR results. Phase 9 verified the web callbacks with injected components and the local guard that refuses neural inference. No Phase 9 hosted web server was launched.
- The live call deadline returns control to the workspace without terminating a busy model thread. Only one live call can remain in progress. A stuck hosted kernel would need a session restart.
- Phase 10 requires owner sign-off on this checkpoint, a permitted and genuinely free target with verified account eligibility and quotas, and hosted end-to-end verification before labeling a deployment as live. Public publishing and Git pushes require explicit approval. If eligible compute remains unavailable, the documented fixture preview and recorded notebook run remain the verified portfolio surfaces.
