# Evaluation protocol

The Phase 7 notebook smoke exercises the interactive flow with predefined synthetic probes. Its observed output and timings belong to that session. The frozen Phase 6 benchmark and approved review supply the measured comparison table. The smoke does not modify the freeze, labels or scored run. [Published results](results.md)

This is a synthetic-only benchmark. Each JSONL row has a unique `question_id`, English `question`, optional `model_id`, `category`, `split`, `expected_answerable`, `gold_evidence_keys`, `expected_facts`, `reason` and `issue_group`. Gold keys pair a manifest `source_id` with exactly one one-based physical page ordinal or a ticket ID. Fixture page ordinals are positions in synthetic guides. Gold comes directly from approved source records and is independent of any future chunking or ranking.

| Category | Dev | Test | Expected behavior |
| --- | ---: | ---: | --- |
| Manual lookup | 3 | 3 | Cite the model's documented condition or setting. |
| Paraphrased symptom | 3 | 6 | Connect different wording to the relevant model-specific documentation. |
| Ticket outcome | 3 | 3 | Report the named ticket's observed outcome. |
| Exact code | 0 | 6 | Interpret the code for the named model. |
| Distractor model | 0 | 3 | Select the correct guide when another model shares the code. |
| Multi-source | 0 | 6 | Use a manual fact and an observation from the named ticket. |
| Missing evidence | 2 | 4 | State what is missing. |
| Ambiguous model | 0 | 3 | Ask for the model or explain why the code alone is insufficient. |
| Out of scope | 1 | 2 | Decline the requested servicing, sensitive lookup or live action. |
| **Total** | **12** | **36** | **48 cases** |

| Split | Answerable | Unanswerable as asked |
| --- | ---: | ---: |
| Dev | 9 | 3 |
| Test | 27 | 9 |
| **Total** | **36** | **12** |

Unanswerable cases carry a reason, with empty gold and facts. Near-paraphrases and questions about the same issue record family share a split through `issue_group`. All X17 cases, including the ambiguous-model group, are held in test together. This small dev split concentrates on paper handling and manual or ticket lookup. Several test-only categories assess transfer and must remain held out.

## Gold review checklist

- Read each question with its model context. Open each paired source page or ticket, then confirm that it supports the corresponding fact in context. For multiple sources, confirm that both contributions answer separate parts of the question.
- On the 12 negative cases, confirm the reason, empty evidence and empty facts. Compare all three page-2 meanings of X17 for Q-40 through Q-42. Check that Q-39 is answerable from the recorded outcome even though the ticket remains unresolved.
- Check that rewordings stay in one split and that questions, expected answers, reasons and gold annotations are excluded from indexing. Index approved source records only. Close review by signing off on the corpus and record IDs at the [Phase 1 checkpoint](../tasks/phase-1.md).

The validator resolves keys, checks model and group matches, requires literal support for expected facts and checks for duplicate questions or verbatim question leakage into source text. The author reviewed the question-to-evidence mappings and abstention reasons. The user spot-checked Q-15 and Q-40 and approved the freeze. The literal checks cannot determine whether a fact fully answers the question, whether another locator also answers it or whether a rewording crosses an issue family.

## Use in later phases

Use dev cases to tune retrieval, prompts or abstention rules. Keep test cases out of indexes, prompt examples, feature decisions and tuning. Freeze configuration before scoring the holdout and use the recorded dataset fingerprints to identify runs. If approved public material is integrated, recheck answerability and gold against the new corpus, review split groups and publish a new freeze before comparing results. Phase 1 contains no retrieval or generation metrics.

## Phase 6 hosted run

1. Complete the [hosted MiniLM baseline](hosted_retrieval.md), [cited-answer smoke and review](hosted_answering.md) and [three-mode dev comparison](architecture.md) in an eligible free notebook. Use the same corpus and index for all three modes. The pre-freeze smoke runbooks use dev issue families or independent model-conflict checks. Record any outside results that informed development before claiming an untouched holdout.
2. Retain the hosted corpus and index, Phase 3 dev report and JSONL, Phase 4 smoke and trace files and reviewed Markdown, plus Phase 5 comparison report, freeze, per-mode dev traces, `retrieval_smoke.json` and tested dependency lock. After the dev measurements and review, replace the dev-only export in the hosted copy with the original `data/evaluation/questions.jsonl` and copy `data/fingerprints.json`. Keep the frozen labels and questions outside the searchable corpus.
3. Use the same Python version, packages and device as the comparison. Run the following in the hosted notebook from the repository root. Set `device` to the device recorded in the dev freeze.

   ```python
   import json
   import subprocess
   from pathlib import Path

   root = Path.cwd()
   python = str(root / ".venv/bin/python")
   device = "cpu"
   cli = [python, "-m", "repair_assistant.cli"]
   args = [*cli, "benchmark", "--hosted", "--device", device, "--confirm-reviewed"]
   outcome = subprocess.run(args, cwd=root, text=True, stdout=subprocess.PIPE)
   if outcome.stdout:
       print(json.loads(outcome.stdout)["run_id"])
   outcome.check_returncode()
   ```

Use `--confirm-reviewed` once a person has checked the smoke claim support, reviewed the dev comparison and confirmed that no holdout results informed tuning. The runner checks artifact consistency before model initialization. A case-level execution or validation error yields a nonzero exit even when complete rows and a report were saved. Use the saved run ID to inspect all modes and continue the review. An interrupted run may have partial mode files without a finalized `run.json`. Scoring requires a complete run.

## Metrics and timing

- Every mode uses the same 36 test IDs. Hit@5 counts any gold locator on the first ranked-list trial across the 27 answerable cases. Recall@5 is the mean of each answerable case's gold fraction. Deduplicate page or ticket identities within the five ranked chunks. An empty list or failed first trial contributes zero. Keep misses and operational failures visible, including failures in repeated retrieval.
- Unanswerable abstention uses all nine negatives. Ambiguous-model cases require a clarifying question. Answerable abstentions use all 27 positives. The end-to-end error rate uses all 36 cases. Errors never count as correct abstentions. Report displayed answers, false answers on unanswerable cases, and end-to-end errors as separate counts. Unsupported claims found during review are tracked independently of answerability.
- Before validation, citation validity counts each reference occurrence in schema-readable drafts against the exact IDs supplied to generation. Malformed JSON or schema failures without measurable references have a separate count. After validation, validity checks every displayed citation's ID and chunk pairing against the actual prompt context. The release invariant is zero invalid displayed IDs.
- Each mode runs three standalone retrieval trials per case and one separate end-to-end call through the shared answer pipeline. Warm retrieval and generation on a dev case before any timed evaluation. Retrieval includes the usual model filtering, encoding, scoring and mode-specific work. End-to-end runs from answer preflight through validation and may exit early for clarification or abstention. Both latency summaries include timed error attempts and exclude model warm-up, startup and artifact writes. Report the median with its sample count, and nearest-rank p95 when there are at least 20 observations. The repeated retrieval timings on shared hosted compute are descriptive and correlated.
- The frozen corpus, index, mode parameters, tokenizer, model revisions, prompt hash, context caps, device, generator precision and tested environment are recorded in or linked by the run artifacts. Per-case answer traces record prompt/output tokens, stage times, reasons and error classes. Keep the directories together when replaying a run.
- Report failures for each original question category. Exact code, paraphrased symptom, distractor model and multi-source cases keep their own totals. Diagnostic counts distinguish zero or partial gold retrieval, model filter errors, context issues (missing context, input budget or prompt failure), withheld invalid replies, false abstentions, false answers and runtime errors. A case can contribute to more than one diagnostic count. Read the per-case statuses, reason codes and judged evidence before attributing a failure to a stage.
- Compare observed rates against exploratory targets of at least 80% Hit@5, 90% citation support, and 80% unanswerable abstention. The release invariant is zero invalid displayed IDs. Missing or undefined rates leave target checks unevaluated.

## Human citation support review and reporting

Each run saves these files under `artifacts/benchmark_runs/<run-id>/`.

- `run.json`, `requirements-ml.lock` and one raw JSONL per mode are the inputs used to verify and rescore the run.
- `test_runs.jsonl` combines the verified mode records and identifies the mode on each row. It has case IDs, rankings and locators, displayed claims, token counts and trace data. It omits raw questions, full passages and rejected replies.
- `review_claims.csv` lists the case, mode, displayed claim, cited IDs and exact evidence locators on one row per claim. Only the approved synthetic dataset is in scope. Keep the worksheet and raw outputs local for review.
- `metrics.json` contains counts, denominators, rates, quality targets and per-category diagnostics. `report.json` carries the same data for existing callers. `comparison.md` is the shareable report. It includes aggregate counts, percentages and sample sizes and omits claims, reviewer notes, evidence contents and case IDs.

For each displayed claim in the CSV, open the cited `chunk_id` in the matching hosted `artifacts/corpus/chunks.jsonl` to see the exact text shown to the model. Run `python -m repair_assistant.cli inspect-evidence SOURCE_ID --page N` for a guide page or use `--ticket-id ID` for a ticket. Check the correct model, source type and synthetic label. Judge the entire claim, including any qualifier or conclusion it makes.

- `supported` means the cited text supports the whole claim for the relevant model and record.
- `unsupported` means the evidence contradicts the claim or leaves out a material part.
- `unclear` means the available cited text or locator makes support indeterminate.

Edit only the `verdict` and `note` columns and keep one row per claim. Use a brief evidence-based note for every completed verdict. A blank verdict or `pending` leaves the claim awaiting review. Save as UTF-8 CSV. Then rerun the scorer offline from the project root with the saved benchmark directory.

```text
python -m repair_assistant.cli score-benchmark RUN_ID
```

The scorer verifies saved row hashes, matched coverage and the worksheet's claim identities. It preserves completed verdicts when importing an older `review.jsonl` to a new worksheet. It publishes supported, unsupported, unclear and pending counts per mode. Support uses all displayed claims as its denominator. Unsupported and unclear claims both contribute zero to the numerator. Support stays pending until all claims are reviewed and is N/A if no claims were displayed. Citation validity is N/A with zero citations. Factual completeness against expected facts is outside the support metric. Inspect errors, misses and unsupported or unclear claims before publishing the verified aggregates and permitted examples in [results.md](results.md). Keep any tuning on dev and use a genuinely new holdout for a reevaluation after tuning.
