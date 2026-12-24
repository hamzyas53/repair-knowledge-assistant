"""Stage only the reviewed Space files in a reproducible local ZIP."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from deploy.space.space import MANIFEST, SNAPSHOT_FILES
from repair_assistant.config import load_config, within_root
from repair_assistant.generation import PROMPT_VERSION
from repair_assistant.ingest import atomic_write, data_path, digest, json_bytes, load_sources
from repair_assistant.ui import SAMPLE_DIGEST, SAMPLE_IMAGE

ROOT = Path(__file__).resolve().parents[1]
SPACE_FILES = ("README.md", "space.py", "requirements.txt", "requirements-preview.txt")
REPO_FILES = ("app.py", "ui.css", "configs/default.json", "notebooks/demo_runtime.py")
MODULES = (
    "__init__.py",
    "chunking.py",
    "config.py",
    "dataset.py",
    "embeddings.py",
    "generation.py",
    "image_input.py",
    "ingest.py",
    "lexical.py",
    "live_lookup.py",
    "pipeline.py",
    "render.py",
    "rerank.py",
    "retrieval.py",
    "schemas.py",
    "ui.py",
    "vector_store.py",
    f"prompts/{PROMPT_VERSION}.prompt",
)
OUTPUTS = {
    "zerogpu": "artifacts/phase-10/space.zip",
    "supabase": "artifacts/phase-11/space-supabase.zip",
}
SYNTHETIC_PATHS = frozenset(SNAPSHOT_FILES[2:])


def read_local(root: Path, name: str) -> bytes:
    if (root / name).is_symlink():
        raise ValueError("the Space bundle requires regular project files")
    return within_root(root, name).read_bytes()


def public_sources(root: Path) -> dict[str, bytes]:
    config = load_config(root)
    original = read_local(root, config.sources)
    freeze = json.loads(read_local(root, config.fingerprints))
    if digest(original) != freeze.get(config.sources):
        raise ValueError("source manifest differs from the reviewed freeze")
    sources = [source for source in load_sources(root, config) if source.status == "approved"]
    if len(sources) != len(SYNTHETIC_PATHS) or {s.local_path for s in sources} != SYNTHETIC_PATHS:
        raise ValueError("the Space requires the four reviewed synthetic source files")

    payload = {}
    for source in sources:
        name = source.local_path
        if (
            source.source_kind not in {"synthetic_manual", "synthetic_tickets"}
            or not source.redistribution_allowed
            or source.url
            or source.metadata_reference_urls
        ):
            raise ValueError("the Space requires redistributable original synthetic sources")
        path = data_path(root, name)
        content = read_local(root, name)
        if (
            path != within_root(root, name)
            or digest(content) != source.checksum
            or source.checksum != freeze.get(name)
        ):
            raise ValueError("synthetic source bytes differ from the reviewed freeze")
        payload[name] = content
    payload["data/sources.json"] = json_bytes([source.model_dump() for source in sources])
    return payload


def build_bundle(root: Path, output: Path, target: str = "zerogpu") -> str:
    payload = public_sources(root)
    payload.update({name: read_local(root, name) for name in REPO_FILES})
    payload.update({name: read_local(root, f"deploy/space/{name}") for name in SPACE_FILES})
    # The builder mounts one requirements file and installs Gradio with its MCP extra.
    shared_requirements = b"\n".join(
        line
        for line in payload["requirements-preview.txt"].splitlines()
        if not line.startswith((b"pydantic==", b"pydantic_core=="))
    )
    if target == "supabase":
        payload["README.md"] = read_local(root, "deploy/space/README-supabase.md")
        payload["requirements.txt"] = b"# Model-free runtime.\npydantic==2.12.5\n"
    payload["requirements.txt"] = shared_requirements + b"\n" + payload["requirements.txt"]
    for module in MODULES:
        name = f"repair_assistant/{module}"
        payload[name] = read_local(root, f"src/{name}")
    sample = read_local(root, SAMPLE_IMAGE)
    if digest(sample) != SAMPLE_DIGEST:
        raise ValueError("label sample differs from the reviewed synthetic fixture")
    payload[SAMPLE_IMAGE] = sample
    payload[MANIFEST] = json_bytes(
        {
            "schema": 1,
            "files": {name: digest(data) for name, data in sorted(payload.items())},
        }
    )
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, data in sorted(payload.items()):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(output, stream.getvalue())
    return digest(stream.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=list(OUTPUTS), default="zerogpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / OUTPUTS[args.target]
    print(f"Space review ZIP SHA-256 {build_bundle(ROOT, output, args.target)}")


if __name__ == "__main__":
    main()
