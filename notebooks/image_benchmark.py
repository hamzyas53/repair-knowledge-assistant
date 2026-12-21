"""Measure the frozen synthetic image cases independently of the text benchmark."""

import json
import subprocess
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

from PIL import __version__ as pillow_version
from pydantic import TypeAdapter

from repair_assistant.image_input import (
    MIN_CONFIDENCE,
    TESSERACT_ARGS,
    ImageInputError,
    approved_models,
    confirmed_query,
    extract_image,
)
from repair_assistant.schemas import Source


def benchmark(
    root: Path,
    fixtures: Path,
    ask: Callable[[str, str, str], dict[str, Any]] | None = None,
) -> dict:
    labels = (fixtures / "labels.json").read_bytes()
    cases = json.loads(labels)["cases"]
    models = approved_models(TypeAdapter(list[Source]).validate_json((root / "data/sources.json").read_bytes()))
    version = subprocess.run(["tesseract", "--version"], check=True, capture_output=True, text=True, timeout=10)
    rows = []
    for case in cases:
        name = case["image"]
        if Path(name).name != name or "\\" in name:
            raise ValueError("Invalid static fixture name")
        data = (fixtures / name).read_bytes()
        if sha256(data).hexdigest() != case["sha256"]:
            raise ValueError(f"Synthetic fixture hash mismatch for case {case['id']}")
        row = {"id": case["id"], "expected_model": case["model"], "expected_code": case["code"],
               "expected_evidence": case["expected_evidence"]}
        try:
            result = extract_image(data, name, models)
        except ImageInputError as exc:
            row.update(ocr_error=str(exc), needs_correction_or_abstention=True)
        else:
            row.update(model=result.model.model_dump(), code=result.code.model_dump())
            agreed = result.model.value is not None and result.code.value is not None and (
                result.model.value, result.code.value
            ) == (case["model"], case["code"])
            row["needs_correction_or_abstention"] = not agreed
            if agreed and case["expected_evidence"] and ask:
                # Only the frozen original synthetic labels substitute for manual confirmation.
                question, model = confirmed_query(result.model.value, result.code.value, models, confirmed=True)
                answer = ask(question, model, "dense")
                retrieved = answer.get("retrieved", [])
                row.update(
                    answer_status=answer["status"], answer_reason=answer["reason"], retrieved=retrieved,
                    evidence_hit=case["expected_evidence"] in retrieved,
                )
        rows.append(row)
    return {
        "tesseract": version.stdout.splitlines()[0],
        "tesseract_args": TESSERACT_ARGS,
        "pillow": pillow_version,
        "minimum_word_confidence": MIN_CONFIDENCE,
        "labels_sha256": sha256(labels).hexdigest(),
        "counts": {
            "images": len(rows),
            "model_exact": sum(r.get("model", {}).get("value") == r["expected_model"] for r in rows if "model" in r),
            "code_exact": sum(r.get("code", {}).get("value") == r["expected_code"] for r in rows if "code" in r),
            "model_labeled": sum(r["expected_model"] is not None for r in rows),
            "model_exact_labeled": sum(
                r["expected_model"] is not None and r.get("model", {}).get("value") == r["expected_model"]
                for r in rows
            ),
            "code_labeled": sum(r["expected_code"] is not None for r in rows),
            "code_exact_labeled": sum(
                r["expected_code"] is not None and r.get("code", {}).get("value") == r["expected_code"]
                for r in rows
            ),
            "correction_or_abstention": sum(r["needs_correction_or_abstention"] for r in rows),
            "expected_evidence_cases": sum(r["expected_evidence"] is not None for r in rows),
            "evidence_attempted": sum("evidence_hit" in r for r in rows),
            "evidence_hits": sum(r.get("evidence_hit", False) for r in rows),
        },
        "cases": rows,
    }
