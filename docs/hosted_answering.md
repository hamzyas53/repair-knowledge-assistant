# Hosted cited-answer smoke check

Finish the [hosted Phase 3 run](hosted_retrieval.md) first. Keep the same verified corpus, embedded Chroma index, dev rows, dev report and tested environment. Use an eligible free notebook with the approved synthetic corpus and dev-only questions. Keep held-out questions and unapproved manuals outside this run. The answering command verifies that the dev rows, reported scores and pinned MiniLM index agree before initializing either model.

The adapter uses the published [Qwen2.5-1.5B-Instruct revision and SafeTensors weights](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/8ee93c2720648b8ffbb4942ceed829eb72978c29). The weight file is about 3.09 GB. Allow additional working memory beyond the file size. Use hosted CUDA only if the free session supplies it and its verified Torch environment supports it. The adapter records the actual device and selects BF16 where supported or FP16 on other CUDA devices. CPU uses FP32. If the hosted runtime cannot load the model, record the failure and leave the smoke check pending. The adapter uses the official chat template, greedy decoding and no tools. [Transformers 4.57.3 chat template API](https://huggingface.co/docs/transformers/v4.57.3/chat_templating)

## Run after the retrieval baseline

Update the hosted copy with the Phase 4 source and prompt. Reuse the resolved Phase 3 Torch and Transformers environment. Run the following in that notebook from the writable project folder. Change `device` to `"cuda"` only when the hosted environment meets the CUDA conditions above.

```python
import json
import subprocess
from pathlib import Path

root = Path.cwd()
python = str(root / ".venv/bin/python")
device = "cpu"
cli = [python, "-m", "repair_assistant.cli"]
subprocess.run([python, "-m", "pip", "install", "-e", "."], cwd=root, check=True)
subprocess.run([python, "-m", "pip", "check"], cwd=root, check=True)

cases = [
    ("manual_lookup", "Which paper size should I use for Legal sheets?", "Lark 220"),
    ("paraphrase", "Why does the preview look like Letter after I loaded longer paper?", "Lark 220"),
    ("ambiguous_model", "For my Mica 410 or Wren 630, how should I load the paper stack?", None),
    ("missing_evidence", "How many millimeters deep is the Lark 220 with its trays closed?", "Lark 220"),
]
results = []
for case, question, model in cases:
    args = [*cli, "answer", question, "--hosted", "--device", device]
    if model:
        args.extend(["--model", model])
    process = subprocess.run(args, cwd=root, capture_output=True, text=True, check=False)
    try:
        result = json.loads(process.stdout)
    except json.JSONDecodeError:
        result = {"status": "error", "reason_code": "process_failure", "claims": []}
    results.append({"case": case, "question": question, "exit_code": process.returncode, **result})

out = root / "artifacts/answers"
out.mkdir(parents=True, exist_ok=True)
(out / "hosted_smoke.jsonl").write_text(
    "".join(json.dumps(row) + "\n" for row in results), encoding="utf-8",
)
checked = [
    row["trace"]["prevalidation_invalid"] for row in results
    if isinstance(row.get("trace", {}).get("prevalidation_invalid"), bool)
]
summary = {
    "cases": len(results),
    "responses_validated": len(checked),
    "prevalidation_invalid_count": sum(checked),
    "execution_or_validation_errors": sum(row["status"] == "error" for row in results),
    "python": subprocess.check_output(
        [python, "-c", "import platform; print(platform.python_version())"], text=True,
    ).strip(),
    "device_requested": device,
}
(out / "hosted_smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(summary)
```

## Citation review

The pre-freeze probes use dev issue families and an independent model-conflict check. Reserve X17 questions for the frozen holdout.

- For each displayed claim, open every cited source with `inspect-evidence SOURCE_ID --page N` or `inspect-evidence SOURCE_ID --ticket-id ID` in the same project. Confirm the selected model, physical page or ticket, correct synthetic label and whether the claim follows from the cited text.
- Record each verdict in a short `artifacts/answers/citation_review.md`. Include the smoke case and run ID, claim text, evidence locator, supported or unsupported verdict and the gap for any unsupported claim. Check that the ambiguous case asks for the model and has no claims. Check whether the missing-evidence case abstains. Report an incorrect answer or operational error as observed.
- Keep the Phase 3 environment record, both smoke files, the review and `answer_runs.jsonl`. The ordinary trace contains identifiers, hashes, token counts, device and precision, timing, status and error class. It omits the raw question, evidence and generated text. The separate smoke file contains only the permitted test inputs and displayed outputs.

## Guardrails and limits

The prompt uses up to five ranked chunks. It counts the actual chat-template tokens, with a 2,048-token input cap and 200 tokens reserved for output. Oversized chunks are skipped whole and keep their original rank-based citation slots. The pipeline never uses an uncalibrated similarity cutoff. It clarifies shared model-specific codes or conflicting model context, abstains for an empty context, and routes recognized hazardous servicing requests to qualified help. The servicing check is a conservative rule over common wording and requires continued review.

The validator accepts a single strict JSON object with at most 150 words of claims. It unwraps a single Markdown code fence when the fence encloses the entire reply. Each claim needs distinct IDs that exist in the exact supplied context. Citation metadata comes from the approved manifest and links use physical page ordinals. Malformed, uncited or unsafe output is withheld on the first attempt. Starting with `answer_v2`, every claim must match a complete sentence in every cited passage after whitespace normalization. One failed match returns `insufficient_evidence` with reason `unsupported_claim` and zero claims. Manual review still checks relevance and context. The frozen `answer_v1` smoke and benchmark artifacts describe the earlier behavior.

The local Phase 10 candidate can recover a bare “What does X17 mean?” or “What does error code X17 mean?” lookup after that sentence check fails. With a selected model, it checks the retrieved prompt context for a unique complete definition in an approved synthetic manual with matching model and error-code metadata. The returned claim quotes that sentence and cites its manual page. Conflicting definitions, a missing manual passage, and other question forms follow the normal abstention path. [Candidate checks](../tasks/phase-10.md#local-fix-for-false-abstention)
