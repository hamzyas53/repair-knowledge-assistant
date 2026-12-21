# Phase 8 checkpoint

Phase 8 adds optional OCR input for original synthetic printer labels. Phase 7's saved run and the frozen Phase 6 benchmark remain available.

## Implementation

- `src/repair_assistant/image_input.py` validates and sanitizes PNG/JPEG bytes, runs Tesseract in Kaggle CPU, and returns typed model and code suggestions with explicit uncertainty. Only confirmed fields produce a text query.
- `notebooks/demo.ipynb` adds an opt-in upload, review and confirmation cell. Typed queries and confirmed image queries share the existing `ask()` entry point. Pillow is an optional package. Tesseract and ipywidgets are needed only for image use in the hosted notebook.
- `tests/fixtures/ocr/` contains 14 original synthetic images and frozen labels. `notebooks/stage_image_benchmark.py` prepares a private benchmark notebook. [Image evaluation](../docs/image_evaluation.md) documents reproducing and interpreting the run.

## Verification

| Command | Observed result |
| --- | --- |
| `./.venv/Scripts/python.exe -m pip install 'Pillow>=12.3,<14' --disable-pip-version-check --no-input` | Installed optional Pillow 13.0.0. |
| `./.venv/Scripts/python.exe notebooks/make_image_fixtures.py` | Wrote 14 original fixtures and labels. Offline tests verified their hashes. |
| `./.venv/Scripts/python.exe notebooks/stage_image_benchmark.py` | Prepared the private synthetic-only draft under `artifacts/phase-8/`. |
| `./.check-deps/kaggle-env/Scripts/python.exe -c "import nbformat; nbformat.validate(nbformat.read('notebooks/demo.ipynb', as_version=4))"` | Passed. The staged benchmark notebook also passed schema validation and Python code compilation. |
| `./.venv/Scripts/python.exe -m pytest --tb=short` and `./.venv/Scripts/python.exe -m ruff check .` | 144 passed and two hosted retrieval tests skipped as expected on Windows. Ruff passed. The first run exposed a pytest test-ID limit for the oversized byte fixture and lint issues. The oversized input now has a dedicated test and the subsequent full run passed. |
| `./.venv/Scripts/python.exe -m pip check` and `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | No broken requirements. All six data fingerprints matched. |
| `graphify query 'answer_question preflight resolve_model Chunk search cite' --budget 450` | Consulted the existing graph and verified the shared text entry point in code. |
| `graphify update src/repair_assistant --no-cluster`, then `graphify cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz` and `graphify diagnose multigraph --graph graphify-out/graph.json` | The initial update hit a denied global Git ignore path. Set process-local Git configuration to `.git/info/exclude` and `GRAPHIFY_OUT` to the existing repository graph directory. One changed file was extracted on the final update. The graph has 295 nodes, 706 edges and 15 communities. Diagnostics found zero missing or dangling endpoints and 49 collapsed relation variants. The installed Graphify skill revision predates the binary. |

## Hosted acceptance

The staged benchmark ran in a separate [private Kaggle draft](https://www.kaggle.com/code/hmzysn/notebook08fadc4051/edit) on CPU with Internet on. The Phase 7 package lock verified under Python 3.13.18 in 118.5 s. The first confirmed image-based request built and reopened the text index in 9,058.1 ms. The draft used Tesseract 5.3.4 and Pillow 13.0.0. The host emitted Kaggle's existing `sitecustomize` warning for missing `wrapt` and continued.

Saved and verified `artifacts/phase-8/image-extraction.json` from the draft's working directory. The export SHA-256 is `52af61395252823e815da25f29abcd33eb83c8221fc6deaab116fef94ad74c98`. Its 14 case IDs, labels SHA-256 `f0ede21d8cd33c3933c061b84213b5383dc0f7cfc1866108642181dd5e1aa6b4`, and runtime bundle SHA-256 `3f45ca22e729de0f25a9867ef7547da2623829a936d9f376ecf90bbda7cf5c7c` matched the local inputs.

Both fields scored 12/14 overall and 9/11 among uniquely labeled cases. Eight of 14 images required correction or abstention. All three predeclared confirmed lookups reached the text pipeline and answered. Two returned the predeclared manual page in the top five. Lark Q08 returned five synthetic tickets and missed its manual-page target. See [image evaluation](../docs/image_evaluation.md) for the per-case failure analysis and metric definitions.

The live widget rendered and blocked a lookup with confirmation unchecked. Chrome automation timed out waiting for the file chooser, so the project owner performed the browser upload manually. They confirmed that uploading `tests/fixtures/ocr/label-02.jpg` automatically filled `FIC-MICA-410` and `N24`. After checking **I confirm these fields**, they changed `N24` to `N25` and observed the checkbox clear. They restored `N24` and finished the check without submitting a lookup.

The project owner restored `enable_image_input = False` and confirmed **Draft Session** showed **Off**. Phase 8 acceptance checks are complete. Phase 9 awaits the owner's prompt.
