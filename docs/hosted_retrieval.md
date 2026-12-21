# Hosted dense retrieval baseline

Use a writable project folder in an eligible free hosted Linux Jupyter session with permitted Internet access. CPU is sufficient. Copy `src/`, `tests/`, `pyproject.toml`, `configs/default.json`, `data/sources.json` and `data/synthetic/`. For evaluation, copy a dev-only export to `data/evaluation/questions.jsonl` in that hosted folder. Prepare the export from the local frozen questions with this Python snippet. Leave the original file intact.

```python
import json
from pathlib import Path

rows = Path("data/evaluation/questions.jsonl").read_text(encoding="utf-8").splitlines()
export = Path("artifacts/dev-export/questions.jsonl")
export.parent.mkdir(parents=True, exist_ok=True)
export.write_text("".join(line + "\n" for line in rows if json.loads(line)["split"] == "dev"), encoding="utf-8")
```

## Hosted setup

Run the following cells in the writable hosted copy. The published versions below are the proposed direct dependencies. The real run must record its exact resolved environment after successful validation. The [pinned MiniLM revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) includes SafeTensors weights. The adapter requires them and disables remote model code. Device defaults to CPU and the model configuration is checked for 384 output dimensions and a 256-token limit. [SentenceTransformers model API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html), [Chroma collection configuration](https://cookbook.chromadb.dev/core/collections/)

```python
import json
import os
import subprocess
import sys
from pathlib import Path

root = Path.cwd()
subprocess.run([sys.executable, "-m", "venv", ".venv"], cwd=root, check=True)
python = str(root / ".venv/bin/python")

def run(*args, env=None):
    process = subprocess.run(
        [python, *args], cwd=root, env=env, check=True, text=True, stdout=subprocess.PIPE,
    )
    return process.stdout

print(run("-m", "pip", "install", "--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.10.0"))
print(run(
    "-m", "pip", "install", "-e", ".[dev]", "sentence-transformers==5.2.2",
    "transformers==4.57.3", "tokenizers==0.22.1", "chromadb==1.5.5",
))
print(run("-m", "pip", "check"))
```

```python
cli = ("-m", "repair_assistant.cli")
ready = json.loads(run(*cli, "build-index", "--hosted", "--prepare-corpus"))
# Each CLI call starts a fresh process. Reopening must preserve the published collection.
reopened = json.loads(run(*cli, "build-index", "--hosted"))
assert ready["collection"] == reopened["collection"]
assert ready["fingerprint"] == reopened["fingerprint"]
chunks = [
    json.loads(line)
    for line in (root / "artifacts/corpus/chunks.jsonl").read_text(encoding="utf-8").splitlines()
]
assert len(chunks) == ready["chunks"] > 0
assert max(chunk["token_count"] for chunk in chunks) <= 180

cases = [
    ("manual_lookup", "Which paper size should I use for Legal sheets?", ["--model", "Lark 220"], "FIC-LARK-220"),
    ("paraphrase", "Why does the preview look like Letter after I loaded longer paper?", ["--model", "Lark 220"], "FIC-LARK-220"),
    ("same_query_other_filter", "Which paper size should I use for Legal sheets?", ["--model", "Wren 630"], "FIC-WREN-630"),
    ("absent", "How many millimeters deep is the printer with its trays closed?", [], None),
]
smoke = []
for name, question, model_args, selected_model in cases:
    result = json.loads(run(*cli, "search", question, "--hosted", *model_args))
    assert result["status"] == "ok" and len(result["hits"]) == 5
    assert result["model_id"] == selected_model
    if selected_model:
        assert all(selected_model in hit["chunk"]["model_ids"] for hit in result["hits"])
    smoke.append({"case": name, "question": question, **result})

output = root / "artifacts/index"
(output / "smoke.json").write_text(json.dumps(smoke, indent=2), encoding="utf-8")
print(run("-m", "pytest", "-m", "hosted", env={**os.environ, "REPAIR_RUN_HOSTED": "1"}))
print(run(*cli, "eval-retrieval", "--hosted"))
(output / "environment.json").write_text(json.dumps({
    "python": run("-c", "import platform; print(platform.python_version())").strip(),
    "device": ready["device"],
    "index_fingerprint": ready["fingerprint"],
    "model_revision": ready["config"]["model_revision"],
    "max_encoder_tokens_observed": max(chunk["token_count"] for chunk in chunks),
}, indent=2), encoding="utf-8")
(root / "requirements-ml.lock").write_text(run("-m", "pip", "freeze", "--exclude-editable"), encoding="utf-8")
```

Review the manual lookup, paraphrase and model-filter hits against their source pointers. The absent query can still return nearby text. The smoke output records that behavior without treating it as answerability. These pre-freeze probes use dev issue families. Reserve the X17 exact-code and wrong-model probes for post-freeze evaluation. Keep the indexed corpus, the index directory, the smoke output, the two dev evaluation artifacts and the resolved hosted lock together. Reinstall the CPU Torch variant from the same wheel index when replaying the lock.

## Ranking and scoring

Each model membership uses a scalar Boolean metadata key, so a record with several model IDs can match any one of them. Canonical IDs and normalized aliases use exact matching. Ambiguous and unknown explicit models get a clarification state before embedding. Chroma filters candidates by model, then Python computes exact cosine similarity over those candidates. Equal scores are ordered by chunk ID. This scans all eligible vectors, which is simple for the current corpus and will cost more on larger indexes. Cosine similarity measures vector alignment. It does not estimate answer correctness. [Chroma metadata filters](https://docs.trychroma.com/docs/querying-collections/metadata-filtering)

The first five ranked chunks contribute their distinct original page and ticket keys. Hit@5 divides the number of answerable cases with at least one matching key by nine. Recall@5 averages each answerable case's matched fraction of its gold evidence. The other three dev cases appear descriptively with null metric values. Keep the holdout outside this run. Only use the resulting scores as a retrieval baseline for this synthetic corpus.
