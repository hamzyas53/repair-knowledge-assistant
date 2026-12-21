# Portfolio evidence

**Repository description** · Evidence-linked lookup for fictional printer manuals and service tickets, with a Gradio fixture preview and a reproducible Kaggle CPU benchmark.

**Résumé bullet** · Built a cited printer-support RAG assistant and benchmarked three retrieval strategies across 108 held-out case-mode trials on Kaggle CPU. Hybrid found gold evidence in the top five for 27 of 27 answerable cases. Audited citation support and abstention failures.

**Interview explanation** · I kept retrieval, generation and evaluation separate so I could compare dense, hybrid and reranked retrieval using one corpus and one prompt. The application checks each citation ID against the chunks the generator actually saw, then resolves it to a source passage. Reviewing the passages exposed a gap between retrieval and answer quality. Hybrid found gold evidence for 27 of 27 answerable cases, and reviewers found support for 32 of its 54 displayed claims. I kept those denominators visible and built a model-free UI preview for a laptop without inference capacity. [Frozen benchmark](results.md)

## Architecture

```mermaid
flowchart LR
    A["Approved synthetic sources"] --> B["Verified page and ticket chunks"]
    B --> C["Embedded Chroma and model-filtered BM25"]
    D["Gradio or Kaggle notebook"] --> E["Question and model preflight"]
    E --> C
    C --> F["Dense, hybrid or cross-encoder reranking"]
    F --> G["Bounded prompt and Qwen generation"]
    G --> H["Claim and citation verification"]
    H --> I["Answer, clarification, abstention or error"]
    J["Local fixed examples"] --> H
```

The fixture preview sends fixed hits and replies through the same answer contract and citation verification. It omits rank and timing displays. The hosted notebook and the Space candidate use the same search and answer entry points. The candidate builds an ephemeral index using verified original source bytes. [Retrieval architecture](architecture.md) · [Deployment gate](deployment.md)

## Recorded notebook evidence

Sanitized summary of the Phase 7 version 2 cold-start rerun on Kaggle CPU with Python 3.13.18. Latencies are measured per query on that run. These are notebook observations.

| Probe | Observed result | Measured total |
| --- | --- | --- |
| Lark 220 X17, dense | Answered that the saved destination address differed from the current printer address. The reply cited **CITE-3**, the fictional Lark manual physical page 2, and **CITE-1**, fictional ticket LARK-06. | 54.037 s |
| Shared X17, dense | Asked which printer model the question concerned. | 1.083 ms |
| Missing Lark depth specification, hybrid with reranking | Withheld the reply with `invalid_schema`. | 37.383 s |
| Paraphrased paper-size issue, hybrid | Returned a claim that conflicted with the recorded ticket outcomes. | 47.882 s |

The export SHA-256 values are `0ceb073ac6f321a6f8eeded03bc34712dc3468641a6cc8d73a2c85a7bade91ac` for HTML and `fc901b8d5127c0764e34c1a744bd7d9815e9bd2fabb28ffbef4ccd553d85ad44` for JSON. The [notebook](../notebooks/demo.ipynb), [frozen benchmark](results.md) and [evaluation protocol](evaluation_protocol.md) describe reproduction. The [desktop and mobile screenshots](ui.md#fixture-screenshots) show the local fixture preview.
