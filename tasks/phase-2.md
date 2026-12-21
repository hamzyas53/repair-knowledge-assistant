# Phase 2 checkpoint

**Offline ingestion is verified.** The hosted tokenizer smoke check and public-manual page review are pending.

Phase 1 was approved before implementation. The source manifest, synthetic corpus and gold freeze were preserved. The local Phase 2 build reads only approved manifest paths and rejects mismatched bytes, missing or unsupported files, traversal and evaluation paths. No public manual was acquired or processed. The original local PDF fixture tested PDF extraction, physical page gaps, and labeled pages. All local build artifacts are Git-ignored.

## Reproduce on Windows

| Command run at the project root | Observed result |
| --- | --- |
| `.\.venv\Scripts\python.exe -m pip install 'pypdf>=6.10,<8'` | Installed pypdf 7.4.2 into the Python 3.11.9 environment. |
| `.\.venv\Scripts\python.exe -m pip install -e '.[dev]'` | Refreshed the editable install with the declared dependency. |
| `.\.venv\Scripts\python.exe -m pip check` | No broken requirements found. |
| `.\.venv\Scripts\python.exe -m pytest` | 45 passed, including 21 new Phase 2 cases. |
| `.\.venv\Scripts\python.exe -m ruff check .` | All checks passed. |
| `.\.venv\Scripts\python.exe -m repair_assistant.cli validate-data` | Phase 1 still validates with 60 tickets, 48 questions, 12/36 split and six fingerprints. |
| `.\.venv\Scripts\python.exe -m repair_assistant.cli build-corpus` | Ran twice. All three artifact hashes matched across runs. |
| `.\.venv\Scripts\python.exe -m repair_assistant.cli inspect-evidence synthetic-manual-lark --page 2` | Resolved physical page 2 and returned the X17 queue-address section. |
| `.\.venv\Scripts\python.exe -m repair_assistant.cli inspect-evidence synthetic-tickets --ticket-id LARK-06` | Resolved the synthetic ticket and its observed retry outcome. |

## Artifact results

- `artifacts/corpus/chunks.jsonl` contains 72 chunks, one per current evidence record. There are 12 synthetic manual pages and 60 tickets from four approved inputs. SHA-256 is `40cf34f2866585c0847a85c340e859ea4d73b9a332dfb6e6db7ed617ad6e72ce`.
- `artifacts/corpus/manifest.json` records input provenance, tokenizer identity and configuration. Corpus fingerprint is `32aaf0678ba5b46c96439969397cd1ea7b073cb6b3853bc3b0e5dd3430bfe5e7`.
- `artifacts/corpus/extraction_report.json` records counts, errors and skips. This build had zero errors and skipped the pending Brother candidate and excluded Epson candidate. For a failed source check the report records the failure and leaves any earlier published chunks and manifest in place. A manifest written last identifies verified chunk bytes. Check both artifact status and checksum before using the output.

Example citation mapping for Q-15 uses `synthetic-manual-lark#page=2` (physical page, model `FIC-LARK-220`) and `LARK-06` (ticket from `synthetic-tickets`). Chunk IDs combine source ID, source checksum, declared revision, evidence locator and ordinal. A page or ticket can span several chunks. Use the evidence locator to cite the original. Keep the chunk fingerprint with the corpus so runs with different tokenizers or configuration can be distinguished.

All 24 distinct gold locators from the unchanged evaluation set resolved to corpus records in a separate cross-check. The notebook Python cells were syntax-checked locally without running the tokenizer.

PDF processing is strict, with a 10 MiB file limit, a maximum of 500 pages, a 2 MiB limit on decoded top-level page streams, and extracted-text limits. These checks bound common large-input cases. Decoder work can still happen before the decoded-size check. Only explicit PDF page-label metadata is recorded. A number drawn as page content may appear in extracted text. Scanned or blank pages are reported as having no extractable text, without OCR.

## Graphify

Loaded Ponytail full and Graphify. Consulted both local graph files, ran `graphify query "validate_dataset Source config CLI" --budget 650`, then verified the relevant code. Refreshed the same graph using the isolated Graphify 0.9.131 executable:

```powershell
$graphify = '.\.check-deps\graphify-env\Scripts\graphify.exe'
& $graphify extract src/repair_assistant --out . --code-only --no-cluster --no-gitignore
& $graphify cluster-only src/repair_assistant --graph graphify-out/graph.json --no-label --no-viz
& $graphify diagnose multigraph --graph graphify-out/graph.json
```

The report is current. The graph has seven source files, 97 nodes and 11 communities. The diagnostic found no missing or dangling endpoints. It reported 222 raw edges and 204 aggregated edges, with 18 same-endpoint relation variants. Graphify still warns about the version difference with the installed skill. The run was source-only with zero semantic tokens.

## Pending gates and trade-offs

- The local counter is deterministic and approximate. The [hosted tokenizer procedure](../docs/hosted_tokenizer.md) pins the publisher revision, checks the 256-token embedding limit and verifies each untruncated chunk at 180 tokens or less. No eligible hosted session was available in this run, so actual encoder-token counts remain unverified.
- Public candidates remain unapproved for corpus use. Original public-manual page spot checks are pending rights clearance, acquisition and user review. The test PDF establishes page handling for the fixture only.
- Chunking keeps overlap within an evidence unit and may use less than 30 tokens to preserve a word boundary or guarantee progress. Search and generation remain future phases.
