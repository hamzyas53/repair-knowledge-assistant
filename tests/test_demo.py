import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from notebooks.make_bundle import bundle

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_cells_compile_without_saved_live_outputs() -> None:
    notebook = json.loads((ROOT / "notebooks/demo.ipynb").read_bytes())
    assert notebook["nbformat"] == 4
    assert len({cell["id"] for cell in notebook["cells"]}) == len(notebook["cells"])
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and not cell["outputs"]
            compile("".join(cell["source"]), f"demo.ipynb/{cell['id']}", "exec")


def test_bundle_contains_only_runtime_and_synthetic_source_inputs(tmp_path) -> None:
    target = tmp_path / "bundle.zip"
    bundle(ROOT, target)
    repeated = tmp_path / "repeat.zip"
    bundle(ROOT, repeated)
    assert repeated.read_bytes() == target.read_bytes()
    with ZipFile(target) as archive:
        assert archive.testzip() is None
        assert {n for n in archive.namelist() if n.startswith("data/")} == {
            "data/sources.json",
            "data/synthetic/tickets.jsonl",
            "data/synthetic/manuals/lark.json",
            "data/synthetic/manuals/mica.json",
            "data/synthetic/manuals/wren.json",
        }
        assert all(not n.startswith("artifacts/") for n in archive.namelist())
        assert (
            archive.read("notebooks/requirements-kaggle-cpu.lock")
            == (ROOT / "notebooks/requirements-kaggle-cpu.lock").read_bytes()
        )


def test_worker_refuses_local_inference_before_model_dependencies(tmp_path) -> None:
    assert importlib.util.find_spec("repair_assistant")
    result = subprocess.run(
        [sys.executable, str(ROOT / "notebooks/demo_runtime.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        input="",
        timeout=15,
        check=False,
    )
    assert result.returncode == 1
    assert json.loads(result.stdout) == {
        "status": "error",
        "reason": "eligible_kaggle_runtime_required",
    }
