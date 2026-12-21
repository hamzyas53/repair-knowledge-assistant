# Data card

## Corpus

The Phase 1 corpus consists of original, fictional English office-printer documentation. The approved inputs are exactly the rows of `data/sources.json` marked `approved`. The validator reads evaluation records separately for integrity checks. The corpus contains only user-facing settings, observations and safe checks.

| Fictional model | Manual source | pages | Tickets |
| --- | --- | ---: | ---: |
| Lark 220 (`FIC-LARK-220`) | `synthetic-manual-lark` | 4 | 20 |
| Mica 410 (`FIC-MICA-410`) | `synthetic-manual-mica` | 4 | 20 |
| Wren 630 (`FIC-WREN-630`) | `synthetic-manual-wren` | 4 | 20 |
| **Total** | | **12** | **60** |

Each guide has one fixture record with its source ID, model ID, `SYNTHETIC` label and four ordered pages. A page includes its one-based physical ordinal, heading, nullable code, issue group and text. Ticket JSONL rows include a fictional model ID, unique ticket ID, nullable error code, symptom, recorded outcome, resolution flag, synthetic flag and issue group. The 25 unresolved tickets represent missing follow-up, an unsuccessful check or a job held for review. Their recorded outcomes are observations about those incidents. A documented incident can answer a question about its history even when the underlying issue is unresolved.

The fixtures cover paper, connectivity, print quality and device status. Each model uses X17 for a different condition. That collision supplies plausible wrong-model evidence and makes a model-free X17 lookup ambiguous. Data is hand-authored, stored in fixed order with stable identifiers and independent of randomness. The checked-in JSON and JSONL files are the canonical inputs.

## Source rights and provenance

The manifest records the source ID, official or fictional title, source kind, model IDs and aliases, URL, revision, SHA-256 checksum, repository-relative path, rights note, redistribution flag, status and metadata reference URLs. The four approved sources are original project fixtures. For public candidates, only source metadata and rights findings are recorded. They have null checksums and local paths, and their redistribution flags are false. No public manual bytes were acquired into the project, ingested or used to author labels.

| Official text-based candidate | Verified edition and models | Decision |
| --- | --- | --- |
| Epson XP-4200/XP-4205 User's Guide | CPD-62196R3, December 2024, XP-4200 and XP-4205 | Excluded. The copyright notice requires prior written permission for reproduction and retrieval-system storage. [Official guide and copyright notice](https://files.support.epson.com/docid/cpd6/cpd62196.pdf#page=257) |
| Brother Online User's Guide for the HL-L2400D family | Version A on the en-US guide page, with HL-L2400D, HL-L2405W, HL-L2420DW, HL-L2460DW, HL-L2460DWXL and HL-L2865DW listed | Pending rights clearance and user review. The PDF is accessible, and Brother's terms restrict reuse beyond personal use without prior permission. [Official guide and edition](https://support.brother.com/g/s/id/htmldoc/printer/cv_hll2460dw/use/index.html?c=us&lang=en&prod=hll2405w_us), [publisher terms](https://support.brother.com/g/s/common/us/us/en/legal.html) |

Before considering a public candidate for ingestion, record rights for the exact edition, intended processing location, indexing, use of answer excerpts and any planned redistribution. Obtain user review before processing and record the acquired file's checksum after rights clearance. Keep proprietary PDFs outside Git. The public corpus is pending.

## Frozen bytes and limits

[`data/fingerprints.json`](../data/fingerprints.json) records six SHA-256 digests, one each for the manifest, ticket set, evaluation set and three manual fixtures. Source checksums independently identify the four approved source files in the manifest. `.gitattributes` preserves LF for the frozen files on Windows. Run `python -m repair_assistant.cli validate-data` from the project root to recalculate the digests and compare them to the freeze. Treat intentional edits as a new freeze with a recorded change and review.

This small synthetic corpus is suitable for testing citation resolution, split discipline and abstention behavior in controlled examples. It has limited language, brands and issue coverage. It cannot establish performance on real printers or real support traffic. See the [evaluation protocol](evaluation_protocol.md) for the split breakdown and review steps.

## Phase 2 derived corpus

The local build reads only the approved manifest entries under `data/` and checks each file's SHA-256 against the entry for its declared revision. It keeps the public candidate statuses in the extraction report. A PDF takes its citation ordinal from the original file order, starting at 1. The PDF page label is recorded when the document defines one. Page labels are display metadata and may differ from ordinals. Pages with no extractable text are reported explicitly, with later page numbers preserved. The original three-page test fixture exercises two labeled text pages around one blank page.

The current local build contains **72 chunks** from **12 manual pages and 60 tickets**. A ticket key is its ticket ID. A manual key has the form `source_id#page=N`. Each record carries the source path, checksum and revision, model IDs and aliases, chunk ordinal, normalized body offsets and exact input text. Section headings from synthetic manuals and error-code punctuation are retained. The window includes a model and context prefix. Its count includes that prefix and special tokens, and the overlap targets 30 body tokens when a whole-word suffix fits. A long record can use several chunks with the same evidence key.

Keep derived bytes under the ignored `artifacts/corpus/` directory. The manifest identifies the chunk file by SHA-256 and includes the tokenizer and configuration in the corpus fingerprint. Before using an existing corpus, check that the report is successful and agrees with the manifest, then verify the chunk checksum. The offline token counts are approximate. The Phase 3 Kaggle tokenizer check measured a maximum of 61 tokens across 72 chunks. The Phase 7 private bundle verifies approved synthetic source hashes and excludes evaluation files. Public manual spot checks require rights clearance and an approved source.
