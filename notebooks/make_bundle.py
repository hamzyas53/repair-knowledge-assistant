"""Create the private Kaggle input from the checked-in demo and synthetic corpus."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def bundle(root: Path, target: Path) -> None:
    paths = [
        "pyproject.toml",
        "configs/default.json",
        "data/sources.json",
        "docs/results.md",
        "notebooks/demo_runtime.py",
        "notebooks/requirements-kaggle-cpu.lock",
    ]
    sources = json.loads((root / "data/sources.json").read_bytes())
    for source in sources:
        if source["status"] != "approved":
            continue
        path = source["local_path"]
        if (
            not source["source_kind"].startswith("synthetic")
            or not source["redistribution_allowed"]
            or not (root / path).resolve().is_relative_to((root / "data/synthetic").resolve())
            or sha256((root / path).read_bytes()).hexdigest() != source["checksum"]
        ):
            raise ValueError("Demo input requires the verified, approved synthetic sources.")
        paths.append(path)
    payload = {name: (root / name).read_bytes() for name in paths}
    package = root / "src/repair_assistant"
    for path in sorted(package.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".prompt"}:
            payload[path.relative_to(root).as_posix()] = path.read_bytes()
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "w") as archive:
        for name, contents in sorted(payload.items()):
            archive.writestr(ZipInfo(name), contents, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "artifacts/phase-7/repair-assistant-demo-input.zip")
    target = parser.parse_args().output
    bundle(root, target)
    print(target)
