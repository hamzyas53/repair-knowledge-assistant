# Repair Knowledge Assistant

Repair Knowledge Assistant helps a reader look up a printer code, setting, or incident outcome and inspect the evidence behind the answer. It covers English, user-facing documentation for three fictional office printers. The hosted holdout and project-owner citation review are complete for all three retrieval modes. [Measured results](docs/results.md)

**Updated public workspace verified on free ZeroGPU.** Revision `ea27dbb` returned one Lark 220 X17 claim with an expandable page 2 citation. The shared X17 query asked for the printer model, and the undocumented tray-depth query returned **Insufficient evidence** with zero claims. [Public demo](https://hmzysn-repair-knowledge-assistant.hf.space/) · [Live screenshots](docs/ui.md#live-demo-screenshots) · [Release verification](tasks/phase-10.md#workspace-interface-update)

The offline Windows suite passed 184 tests, including Chrome checks for keyboard navigation, responsive controls, and expandable citations. Two tests require hosted runtimes. [Offline verification](tasks/phase-10.md#workspace-interface-update)

**Next deployment planned.** Phase 11 keeps the Hugging Face Space and its current demo link as the only frontend. A Supabase Edge Function will handle retrieval and citation checks, and OpenRouter's Liquid LFM3-1.7B Free endpoint will generate live answers. The deployed Space keeps its ZeroGPU full-question lookup until the replacement is verified. The recorded examples, the lookup function, its quota migration, and the Supabase Space package are built and tested locally with stubbed inference. They are not deployed. Hosted verification of the new route is pending. [Phase 11 plan](tasks/phase-11.md) · [Claude Code prompts](tasks/phase-11-claude-prompts.md)

## Web workspace

Run the Gradio fixture preview on Windows with Python 3.11. It exercises the app's answer and citation checks with predetermined questions and replies.

On a wide screen, the question and evidence sit side by side. On a phone, use **Go to answer** to jump from the lookup controls to the result.

```powershell
py -3.11 -m venv .check-deps/ui-env
./.check-deps/ui-env/Scripts/python.exe -m pip install -c requirements-ui-win-py311.lock -e '.[ui]'
./.check-deps/ui-env/Scripts/python.exe app.py
```

Open [the local workspace](http://127.0.0.1:7860). Try **X17 on Lark 220**, expand both citations, then try **Shared error code** or **Missing specification**. The synthetic Mica label illustrates the OCR review and confirmation flow with fixed suggestions. The preview uses no model weights. [Web setup, modes and screenshots](docs/ui.md)

## Reproducibility notebook

Open the [notebook](notebooks/demo.ipynb) for recorded Phase 6 examples and the interactive Kaggle workflow. The notebook takes a question, optional printer model and retrieval mode. It shows the answer status, cited passages, ranked sources and measured timing. Open a source row to read its ticket or manual page. The [Phase 7 checkpoint](tasks/phase-7.md) records the clean Kaggle CPU run, its smoke exports, a withheld answer and a claim contradicted by its citations.

| Example | Model | What it exercises |
| --- | --- | --- |
| What does X17 mean on the Lark 220? | Lark 220 | Exact code and model filtering |
| Why does the preview look like Letter after I loaded longer paper? | Lark 220 | A paraphrase of the documentation |
| What does X17 mean? | Unspecified | Clarification when models share a code |
| How many millimeters deep is the Lark 220 with its trays closed? | Lark 220 | Missing evidence and the risk of a false answer |

Approved sources → verified chunks → embedded Chroma index → dense, BM25 fusion or cross-encoder ranking → bounded Qwen prompt → validated claims and source details. [Architecture](docs/architecture.md)

## Run on Windows

From a PowerShell prompt at the project root with Python 3.11 available:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
.\.venv\Scripts\python.exe -m repair_assistant.cli validate-data
.\.venv\Scripts\python.exe -m repair_assistant.cli build-corpus
.\.venv\Scripts\python.exe -m repair_assistant.cli inspect-evidence synthetic-manual-lark --page 2
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
```

If the Python launcher is unavailable, use the full path to a Python 3.11 executable for the first command. Use `-e .` for the core-only install. The install may need PyPI access. Validation, tests and lint run offline after installation. The CLI emits a JSON summary on success and a JSON diagnostic with exit code 1 on invalid data. Run it from the project root or pass `validate-data --root PATH`.

## Run in a free private Kaggle notebook

1. Build the approved synthetic input with `./.venv/Scripts/python.exe notebooks/make_bundle.py --output artifacts/phase-8/repair-assistant-demo-input.zip`. Attach that ZIP as a private Kaggle input and import `notebooks/demo.ipynb`. If Kaggle expands the archive, upload a byte-for-byte copy named `repair-assistant-demo-input.zip.bin`. The notebook accepts either filename.
2. Use a fresh CPU session with Internet enabled. Phase 6 measured Python 3.13.18, PyTorch 2.10.0+cpu, Transformers 4.57.3, Sentence Transformers 5.2.2, Tokenizers 0.22.1 and Chroma 1.5.5. The setup cell checks the full archived package lock before indexing.
3. Run the notebook top to bottom, then edit the input cell and rerun it. Keep the observed smoke exports in `/kaggle/working/repair-demo-smoke/`. Model files download directly from their pinned repositories. Inference runs in the hosted CPU session with no inference API cost. Free access, session lifetime and capacity vary. The notebook runs only while its session is active. [Kaggle notebook setup](https://www.kaggle.com/docs/notebooks)

### Optional image input

In the notebook's optional OCR cell, enable image input and choose an original synthetic printer label or status screenshot. Review or type the suggested model and error code, confirm both fields, then select **Look up code** to use the existing text pipeline. The cell accepts single-frame PNG and JPEG files up to 5 MiB and 12 megapixels. It clears the uploaded bytes and strips metadata before Tesseract runs. Keep widget state saving off and exclude people, serial numbers, and client data. The text query remains available when OCR or its optional controls are unavailable. [Image evaluation and reproduction](docs/image_evaluation.md)

The first live request reconstructs the index from the attached source bytes. To reconstruct explicitly from the hosted project directory after setup, use the following commands:

```bash
.venv/bin/python -m repair_assistant.cli build-index --prepare-corpus --hosted --device cpu
.venv/bin/python -m repair_assistant.cli build-index --hosted --device cpu
```

If a GPU is unavailable, use the documented CPU setup. If a package or model download fails, check Internet access, capacity and the failing command in the notebook output. If validation reports corrupt source bytes or a stale index, recreate the ZIP from the approved sources and use a fresh runtime. Keep the Phase 6 benchmark artifacts with their original checksums.

## Safety, privacy and results

Upload only the verified project bundle. Keep real client files, private identifiers and untrusted documents outside this workflow. Public manual candidates are metadata entries. A future privately supplied PDF requires source rights and user review before hosted processing. The current demo indexes the original synthetic corpus.

The pipeline treats retrieved text as untrusted data, pins model revisions and disables remote model code. The `answer_v2` pipeline checks that each claim quotes a complete sentence from every passage it cites. If any claim fails, the entire reply is withheld as insufficient evidence. This can cause abstentions on useful paraphrases or answers that require combining facts. Hazardous internal servicing is outside the demo scope. [Data card](docs/data_card.md) · [Evaluation protocol](docs/evaluation_protocol.md) · [Limitations](docs/limitations.md) · [Third-party attribution](docs/third_party.md)

The frozen Kaggle CPU evaluation used `answer_v1` and ran 36 cases per strategy, including 27 answerable and nine unanswerable cases.

| Strategy | Hit@5 | Supported claims | Unanswerable abstentions | Answer errors |
| --- | ---: | ---: | ---: | ---: |
| Dense | 26/27 | 32/53 | 3/9 | 3/36 |
| Hybrid | 27/27 | 32/54 | 3/9 | 3/36 |
| Hybrid + reranking | 24/27 | 30/51 | 3/9 | 3/36 |

The run recorded nine schema errors. Citation support and unanswerable abstention fell below the project targets in each mode. [Evaluation protocol](docs/evaluation_protocol.md) · [Full results and timing](docs/results.md)

## Corpus and benchmark

- [Source manifest](data/sources.json) records four approved synthetic sources and two official public-manual candidates. One public candidate is pending permission and one is excluded. Both are metadata-only.
- The synthetic corpus contains 60 tickets and 12 fictional manual pages for three models. [SHA-256 fingerprints](data/fingerprints.json) cover the approved corpus, manifest and question file.
- [Evaluation questions](data/evaluation/questions.jsonl) include 48 cases, with 12 dev and 36 test. Gold keys identify physical page ordinals or ticket IDs before retrieval exists. Keep evaluation files outside any future index.
- [Data card](docs/data_card.md), [evaluation protocol](docs/evaluation_protocol.md) and [Phase 1 checkpoint](tasks/phase-1.md) document source rights and the gold freeze.
- The build writes `chunks.jsonl`, `manifest.json` and `extraction_report.json` in the ignored local `artifacts/corpus/` directory. Each chunk points to one source page or ticket. The local CLI uses a deterministic approximate counter. Use the [hosted tokenizer instructions](docs/hosted_tokenizer.md) to verify encoder token counts. The [Phase 2 checkpoint](tasks/phase-2.md) records checks and open gates.
- The hosted retrieval commands are `build-index`, `search` and `eval-retrieval`. See the [hosted retrieval runbook](docs/hosted_retrieval.md) and [Phase 3 checkpoint](tasks/phase-3.md) for setup, scoring and pending verification.
- The hosted `answer` command requires a measured Phase 3 baseline for its index. See the [hosted answering runbook](docs/hosted_answering.md) and [Phase 4 checkpoint](tasks/phase-4.md).
- Use `--mode dense`, `--mode hybrid`, or `--mode hybrid_rerank` on hosted `search`, `eval-retrieval`, and `answer`. The default is dense. The [retrieval architecture and comparison runbook](docs/architecture.md) and [Phase 5 checkpoint](tasks/phase-5.md) document the fixed settings and pending measurements.
- Phase 6 adds the hosted `benchmark` command and the offline `score-benchmark` command. A run saves a CSV claim-review worksheet, machine-readable metrics and a shareable comparison. See the [benchmark protocol](docs/evaluation_protocol.md), [results status](docs/results.md), [limitations](docs/limitations.md), and [Phase 6 checkpoint](tasks/phase-6.md).

Local work uses the Python core/dev environment. Neural runs require an eligible free hosted Jupyter notebook that meets the project constraints. See [the phase workflow](AGENTS.md).
