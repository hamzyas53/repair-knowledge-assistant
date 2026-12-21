# Phase 7 checkpoint

The corrected private Kaggle CPU run completed and its smoke exports are preserved. The interactive editor also ran the default and edited queries. Phase 6 results remain the measured benchmark. Phase 7 is ready for owner sign-off.

## Deliverables

- `notebooks/demo.ipynb` contains the private Kaggle setup, editable question/model/mode cell, actual Phase 6 excerpts, live smoke cases and the frozen comparison table. The notebook uses a single isolated Python process for model reuse. It runs the library's approved-corpus build, index reopen, search and answer pipeline. The existing benchmark and answer CLI gates retain their original entry points.
- The notebook distinguishes clarification, abstention, withheld answers and execution failures. The renderer presents escaped claim text, checked sources in expandable details, synthetic labels and physical page numbers. Public PDF links use the approved HTTPS manifest URL and a physical page fragment. The actual corpus is synthetic. The public-link path used a local fixture.
- `artifacts/phase-7/repair-assistant-demo-input.zip` is a deterministic, 28-member private input with Python source, the exact measured CPU lock, approved synthetic source fixtures and published aggregates. The corrected bundle SHA-256 is `a7be0ff362c8aaec8e65aa6c6d36b3b3b09c6bc49eca1bb69dbc18d1d7f2887d`. The bundle excludes the evaluation split, private review notes, saved indexes and weights.
- `artifacts/phase-7/recorded-demo.html` replays five actual cases from Phase 6 run `dc37779c16e44a78b79f382c5b38513f`. It resolves the saved citation IDs and first standalone ranks through the verified Phase 3 hosted corpus. The excerpts are Q-13, Q-20 and Q-43 in hybrid, Q-40 in dense, and Q-46 in hybrid with reranking. The saved records show an exact-code answer, a paraphrase, a clarification, a false answer and an `invalid_schema` error. Observed end-to-end times were 51.620 s, 45.650 s, 0.0003 s, 38.624 s and 35.813 s in that order. These timings came from Phase 6.
- The README documents architecture, Windows setup, private Kaggle rebuild, troubleshooting, source rights, guardrails, measured results and a résumé bullet. [Third-party attribution](../docs/third_party.md) identifies the pinned upstream models and libraries.

## Verification

| Command | Observed result |
| --- | --- |
| `./.venv/Scripts/python.exe -m pytest` | 130 passed and two skipped. Both skips require hosted model runtimes. Five added tests cover notebook code compilation, bundle contents and repeatability, the local inference guard, citation details and links, and query routing with model-free adapters. |
| `./.venv/Scripts/python.exe -m ruff check .` | Passed. The initial pass caught an unused notebook import and a test import ordering issue. Both were corrected. |
| `./.venv/Scripts/python.exe -m repair_assistant.cli validate-data` | Passed. All six approved fingerprints matched. |
| `./.venv/Scripts/python.exe -m pip check` | No broken requirements. |
| `./.venv/Scripts/python.exe notebooks/make_bundle.py` | Wrote the private ZIP. Archive CRC and byte-for-byte lock match checked offline. |
| `./.check-deps/kaggle-env/Scripts/python.exe -c "import nbformat; nbformat.validate(nbformat.read('notebooks/demo.ipynb', as_version=4))"` | Passed Jupyter schema validation using the existing isolated Kaggle tooling. |
| `./.check-deps/graphify-env/Scripts/graphify.exe query 'answer_question cite ranked_hits build_index open_index MiniLMEncoder' --budget 620` | Consulted the existing code-only graph before implementation. |
| `graphify update src/repair_assistant --no-cluster` followed by `graphify cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz` and `graphify diagnose multigraph --graph graphify-out/graph.json` | Used the installed isolated binary. One Python file re-extracted, 17 AST hashes match, 272 nodes, 651 graph edges, 14 communities, zero missing or dangling endpoints and 46 collapsed relation variants. The installed skill revision predates the binary. |

The repository check used `git -c core.excludesFile=NUL ls-files -co --exclude-standard` to inspect candidate files with a credential-pattern and extension scan. The only PDF is the original three-page test fixture. The root Phase 3 archive is now ignored and remains on disk. No weights, raw proprietary files, credentials or run logs appeared in the candidate files. Independently verified the final Phase 6 worksheet and merged trace hashes and matched the notebook's source table to the official scorer results.

## Hosted acceptance

### Kaggle CLI follow-up

The default Windows sandbox blocked HTTPS to `api.kaggle.com:443` with `[WinError 10013] An attempt was made to access a socket in a way forbidden by its access permissions`. With network permission, `kaggle kernels list --mine --csv` listed the Phase 6 notebook. The requested `kaggle kernels status hmzysn/notebook1b01d46492` returned `404 Client Error: Not Found` from `https://api.kaggle.com/v1/kernels.KernelsApiService/GetKernelSessionStatus`. The saved-output listing was empty. `kaggle kernels pull hmzysn/notebook1b01d46492 -m -p <temp-dir>` succeeded and confirmed the notebook was private.

To preserve the Phase 6 notebook, the CLI created a separate private Phase 7 notebook and dataset. Kaggle extracted both the direct ZIP upload and a wrapper ZIP. Dataset version 3 preserved the first 58,746-byte bundle under `repair-assistant-demo-input.zip.bin`. The notebook accepts either filename and retains its ZIP validation. The first bundle is preserved under `artifacts/phase-7/live-v1/` with SHA-256 `370150960272c8ce5405acdd40d971899f6abbbdd663981ae24cfbdfa19ca0ae`.

| Command | Observed result |
| --- | --- |
| `kaggle datasets create -p <dataset-dir> -q`, then `kaggle datasets version -p <wrapped-dir> -m "Preserve the original Phase 7 ZIP inside the transport wrapper" -q` | Private dataset created. Versions 1 and 2 exposed extracted files. |
| `kaggle datasets version -p <binary-dir> -m "Keep the original ZIP bytes as a binary notebook input" -q`, then `kaggle datasets files hmzysn/repair-assistant-phase-7-input-20261221 -v` | Version 3 listed the intact binary upload by filename and size. |
| `kaggle kernels push -p <notebook-dir>` | Started private [Phase 7 notebook](https://www.kaggle.com/code/hmzysn/repair-assistant-phase-7-demo-20261221) version 1 with the private input attached, GPU and TPU disabled, and Internet enabled. |
| `kaggle kernels status hmzysn/repair-assistant-phase-7-demo-20261221/1` | `KernelWorkerStatus.COMPLETE`. The smoke assertions passed. |
| `./.venv/Scripts/python.exe -m pytest`, `./.venv/Scripts/python.exe -m ruff check .`, the Jupyter schema check, `validate-data` and `pip check` | 130 passed and two hosted-runtime skips. Ruff and Jupyter validation passed. All six data fingerprints matched. No dependency conflicts. |

The CLI was the existing `./.check-deps/kaggle-env/Scripts/kaggle.exe`. The existing code-only graph remains current for `src/repair_assistant`. This follow-up changed the notebook, its worker, a test fixture and documentation.

### Version 1 results

The run used Python 3.13.18. Package setup took 115.5 s and the successful index setup took 1,748.5 ms. Kaggle completed the run and rendered the notebook. The evidence row for the synthetic manual's physical page 2 expanded in the Kaggle viewer and displayed its passage.

| Probe | Observed result |
| --- | --- |
| Editable first query | `notebook_runtime_failure KeyError`. The corpus build had returned a manifest without a `status` key, then the notebook worker tried to read that key. The manifest was already saved when the smoke cell started. |
| Exact code, dense | `answered/supported`. The claim that X17 indicates an address mismatch matched Lark manual page 2. |
| Paraphrase, hybrid | `answered/supported` is the pipeline status. The claim that correcting the document page size resolved the preview issue contradicts its cited tickets LARK-05 and LARK-03. Both say the issue remained open. |
| Missing evidence, hybrid with reranking | `error/invalid_schema`. The generated reply was withheld and no printer depth was displayed. |
| Ambiguous model, dense | `insufficient_evidence/ambiguous_model`. Asked for the printer model. |
| Invalid mode | `error/notebook_runtime_failure`, `ValueError`. Deliberate diagnostic. |

Kaggle's Python startup emitted `ModuleNotFoundError: No module named 'wrapt'` from `sitecustomize`. Package validation and the saved run completed. The versioned Kaggle SDK `download_kernel_output` retrieved the byte-for-byte smoke exports from `repair-demo-smoke/`. The local paths are `artifacts/phase-7/live-v1/repair-demo-smoke/observed.json`, `artifacts/phase-7/live-v1/repair-demo-smoke/observed.html` and `artifacts/phase-7/live-v1/execution-redacted.log`. The JSON's input hash matches the original bundle above.

### Version 2 cold-start rerun

The worker now relies on `build_corpus()` to raise on extraction errors and proceeds directly to index build after a successful return. The existing model-free test now supplies a manifest without a `status` field. A new notebook assertion checks first-query retrieval after writing the smoke exports. Pytest still passed with 130 passed and two hosted-runtime skips. Ruff and Jupyter validation passed.

`./.venv/Scripts/python.exe notebooks/make_bundle.py` built the corrected 58,705-byte ZIP. A second build matched byte for byte and all 28 entries passed CRC validation. `kaggle datasets version -p <binary-dir> -m "Exercise the cold-start query with the corpus manifest contract fixed" -q` created input version 4. `kaggle datasets files hmzysn/repair-assistant-phase-7-input-20261221/4 -v` verified the binary filename and size. `kaggle kernels push -p <notebook-dir>` started private notebook version 2 pinned to input version 4. `kaggle kernels status hmzysn/repair-assistant-phase-7-demo-20261221/2` returned `KernelWorkerStatus.COMPLETE` at 02:16:50 UTC on December 21, 2026. Export requests while the worker was still publishing returned HTTP 404. Both files downloaded after completion.

Python 3.13.18 verified the package lock in 117.9 s. The first editable query built and reopened the index in 10,983.5 ms, retrieved evidence, and passed the new assertion. The export's bundle fingerprint matched the corrected local ZIP. The HTML contained 21 expandable evidence rows. The execution log was saved with credential and signed URL patterns redacted.

| Probe | Observed result | End-to-end |
| --- | --- | ---: |
| Exact code, dense | Answered the X17 address mismatch with the synthetic manual's physical page 2 citation. | 54.037 s |
| Paraphrase, hybrid | Returned a paper-size answer. The claim that changing the document page size resolved the preview issue again contradicted LARK-05 and LARK-03. | 47.882 s |
| Missing evidence, hybrid with reranking | Withheld the generated response as `invalid_schema`. | 37.383 s |
| Ambiguous model, dense | Asked for the printer model with `ambiguous_model`. | 1.083 ms |
| Invalid mode | Showed the deliberate `notebook_runtime_failure` diagnostic with `ValueError`. | — |

The versioned Kaggle SDK `download_kernel_output` saved the two outputs from `repair-demo-smoke/`. The setup log came from `kaggle kernels logs hmzysn/repair-assistant-phase-7-demo-20261221/2` using the SDK equivalent.

| Local artifact | SHA-256 |
| --- | --- |
| `artifacts/phase-7/live-v2/repair-demo-smoke/observed.json` | `fc901b8d5127c0764e34c1a744bd7d9815e9bd2fabb28ffbef4ccd553d85ad44` |
| `artifacts/phase-7/live-v2/repair-demo-smoke/observed.html` | `0ceb073ac6f321a6f8eeded03bc34712dc3468641a6cc8d73a2c85a7bade91ac` |
| `artifacts/phase-7/live-v2/execution-redacted.log` | Setup, smoke and render evidence. |

### Interactive editor verification

A fresh Kaggle CPU draft with Internet enabled verified its dependencies in 104.3 s. The default dense query answered X17 with the address mismatch and a physical page 2 citation. Its cold index setup took 9,927.5 ms. In the same draft, changed the question to `What does X17 mean?`, the model to `None` and the mode to `hybrid`. The rerun showed the hybrid strategy, `ambiguous_model` and “Which printer model is this for?” Restored the default cell and stopped the temporary draft session.

The clean-run gate covers package installation, model loading, embedded index creation/reopen, actual inference and notebook-hosted display. The replay demonstrates prior measured behavior. Local checks exercise the same interfaces with fixtures. This checkpoint ends at Phase 7.
