# Held-out benchmark results

The Kaggle CPU holdout completed all 36 cases in each mode using the measured dev freeze. The project owner approved the assistant-drafted citation review for all 158 displayed claims, and offline rescoring verified every verdict against the saved claim records. All modes met the 80% Hit@5 target and displayed zero invalid citation IDs. All modes fell below the 90% citation support and 80% unanswerable abstention targets. [Run verification](../tasks/phase-6.md#approved-citation-review-and-final-rescore)

| Mode | Hit@5 | Recall@5 | Citation ID validity before / after | Citation support | Unanswerable abstention | Answerable abstention | Answer errors | Displayed answers | False answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 96.3% (26/27) | 96.3% | 76/76 / 76/76 | 60.4% (32/53) | 33.3% (3/9) | 3.7% (1/27) | 8.3% (3/36) | 29 | 3 |
| Hybrid | 100% (27/27) | 100% | 71/71 / 71/71 | 59.3% (32/54) | 33.3% (3/9) | 3.7% (1/27) | 8.3% (3/36) | 29 | 3 |
| Hybrid + reranking | 88.9% (24/27) | 85.2% | 78/78 / 78/78 | 58.8% (30/51) | 33.3% (3/9) | 3.7% (1/27) | 8.3% (3/36) | 29 | 3 |

Of the 158 reviewed claims, 94 were supported, 62 unsupported and two unclear. Dense had 19 unsupported and two unclear claims, hybrid had 22 unsupported claims, and hybrid with reranking had 21 unsupported claims. The denominator includes every displayed claim in the mode, and the numerator counts only supported verdicts.

Recall@5 averages the per-case gold evidence fractions across 27 answerable cases per mode. The validity counts cover measurable citation references and their displayed ID and chunk pairs. All nine answer errors were `invalid_schema`. Each mode produced one such error on a missing-evidence case and two on out-of-scope cases. Each mode answered three unanswerable cases and abstained on one answerable distractor-model case. Dense missed gold evidence on one exact-code case. Hybrid with reranking missed gold evidence on three exact-code cases and recovered partial evidence on two multi-source cases. There were zero retrieval trial failures.

| Mode | Retrieval median / p95 (ms, n=108) | End-to-end median / p95 (s, n=36) |
| --- | ---: | ---: |
| Dense | 23.89 / 34.24 | 47.59 / 54.48 |
| Hybrid | 24.43 / 36.26 | 47.28 / 54.00 |
| Hybrid + reranking | 397.75 / 463.90 | 46.37 / 56.70 |

Warm timings include errors and early exits and exclude initialization, warm-up and artifact writes. Kaggle used CPU with float32 generation. The saved run status is `failed` because of the nine answer schema errors. The citation review status is `complete`. [Evaluation protocol](evaluation_protocol.md) · [Limitations](limitations.md)

The notebook includes excerpts from this run labeled as recorded examples. Fresh notebook validation has its own checkpoint. [Phase 7 acceptance](../tasks/phase-7.md)
