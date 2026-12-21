"""Stage a private Kaggle benchmark notebook with only original synthetic inputs."""

import json
from base64 import b64encode
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from make_bundle import bundle

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    output = ROOT / "artifacts/phase-8"
    archive = output / "repair-assistant-demo-input.zip"
    bundle(ROOT, archive)
    fixtures = ROOT / "tests/fixtures/ocr"
    labels = json.loads((fixtures / "labels.json").read_bytes())
    fixture_zip = BytesIO()
    with ZipFile(fixture_zip, "w") as zipped:
        for name in ["labels.json", *(case["image"] for case in labels["cases"])]:
            zipped.writestr(ZipInfo(name), (fixtures / name).read_bytes(), compress_type=ZIP_DEFLATED)
    notebook = json.loads((ROOT / "notebooks/demo.ipynb").read_bytes())
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    setup = "".join(cells["demo-2"]["source"])
    start = setup.index("archives =")
    end = setup.index("if len(archives)", start)
    embedded = b64encode(archive.read_bytes()).decode("ascii")
    setup = setup[:start] + f"""from base64 import b64decode
hosted_bundle = working / "repair-assistant-demo-input.zip"
hosted_bundle.write_bytes(b64decode({embedded!r}))
archives = [hosted_bundle]
""" + setup[end:]
    cells["demo-2"]["source"] = setup.splitlines(keepends=True)
    encoded_fixtures = b64encode(fixture_zip.getvalue()).decode("ascii")
    benchmark = (ROOT / "notebooks/image_benchmark.py").read_text(encoding="utf-8")
    smoke = f"""sys.path.insert(0, str(project / "src"))
{benchmark.removeprefix(benchmark.splitlines()[0]).lstrip()}
from IPython.display import FileLink
from io import BytesIO
from tempfile import TemporaryDirectory

with TemporaryDirectory() as temp:
    with ZipFile(BytesIO(b64decode({encoded_fixtures!r}))) as prepared:
        prepared.extractall(temp)
    report = benchmark(project, Path(temp), ask)
report["bundle_sha256"] = sha256(hosted_bundle.read_bytes()).hexdigest()
report["python"] = platform.python_version()
output = working / "image-extraction.json"
output.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
print(json.dumps(report["counts"], indent=2))
display(FileLink("image-extraction.json"))
"""
    smoke_cell = {
        "cell_type": "code", "id": "ocr-smoke", "metadata": {},
        "source": smoke.splitlines(keepends=True), "outputs": [], "execution_count": None,
    }
    notebook["cells"] = [cells[key] for key in ("demo-2", "demo-4")] + [smoke_cell]
    notebook["cells"].extend(cells[key] for key in ("ocr-intro", "ocr-input"))
    target = output / "phase-8-kaggle-benchmark.ipynb"
    target.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
