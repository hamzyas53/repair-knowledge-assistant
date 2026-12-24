"""Bootstrap the audited bundle on loopback or an explicitly selected Space."""

import argparse
import json
import os
import sys
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
MANIFEST = "bundle-manifest.json"
SNAPSHOT_FILES = (
    "configs/default.json",
    "data/sources.json",
    "data/synthetic/manuals/lark.json",
    "data/synthetic/manuals/mica.json",
    "data/synthetic/manuals/wren.json",
    "data/synthetic/tickets.jsonl",
)
GPU_SECONDS = 60


class StartupError(ValueError):
    pass


def deployment_mode(env: Mapping[str, str], *, linux: bool) -> str:
    mode = env.get("REPAIR_MODE", "fixture")
    identity = env.get("SPACE_ID")
    if mode in ("fixture", "supabase") and not identity:
        return mode
    if mode not in ("live", "supabase"):
        raise StartupError(
            "Select fixture for loopback or explicitly set REPAIR_MODE to live or supabase."
        )
    if mode == "live" and (
        not linux or env.get("ACCELERATOR") != "zero" or env.get("SPACES_ZERO_GPU") != "1"
    ):
        raise StartupError("Live mode requires the Hugging Face ZeroGPU hardware setting.")
    if not identity or identity != env.get("REPAIR_SPACE_ID") or identity.count("/") != 1:
        raise StartupError("Set REPAIR_SPACE_ID to the approved owner and Space name.")
    return mode


def verify_bundle(root: Path) -> None:
    root = root.resolve()
    try:
        manifest = json.loads((root / MANIFEST).read_bytes())
        files = manifest["files"]
        if manifest["schema"] != 1 or not set(SNAPSHOT_FILES) <= files.keys():
            raise ValueError
        for name, expected in files.items():
            path = root / name
            if (
                path.is_symlink()
                or not path.resolve().is_relative_to(root)
                or sha256(path.read_bytes()).hexdigest() != expected
            ):
                raise ValueError
    except (AttributeError, OSError, KeyError, TypeError, ValueError) as exc:
        raise StartupError(
            "Bundle integrity check failed. Rebuild or re-extract the reviewed ZIP."
        ) from exc


def worker_backend(root, generator, session_factory):
    """Keep one index and session per worker, outside the published source tree."""
    worker = None

    def answer(question, model, mode):
        nonlocal worker
        # Construct Chroma inside the GPU worker instead of carrying its threads across the fork.
        if worker is None:
            temporary = TemporaryDirectory(prefix="repair-index-")
            work = Path(temporary.name)
            try:
                for relative in SNAPSHOT_FILES:
                    output = work / relative
                    output.parent.mkdir(parents=True, exist_ok=True)
                    copyfile(root / relative, output)
                session = session_factory(work, generator=generator)
            except Exception:
                temporary.cleanup()
                from repair_assistant.ui import RuntimeUnavailable

                raise RuntimeUnavailable from None
            worker = (temporary, session)
        return worker[1].answer(question, model, mode)

    return answer


def lookup_client(root: Path):
    from repair_assistant.live_lookup import LiveLookup

    try:
        return LiveLookup.from_env(root, os.environ)
    except ValueError as exc:
        raise StartupError(
            "Set both REPAIR_LOOKUP_SECRET and an HTTPS REPAIR_LOOKUP_URL, or neither."
        ) from exc


def build_server(root: Path, mode: str):
    if mode == "live":
        # The host's CUDA emulation must initialize before Torch or Transformers.
        import spaces

        from app import create_server
        from notebooks.demo_runtime import DemoSession
        from repair_assistant.generation import QwenGenerator
        from repair_assistant.ui import UIService

        generator = QwenGenerator("cuda")
        generator.warm_weights()
        service = UIService(root, worker_backend(root, generator, DemoSession), fixture=False)
        # Only the question box is scheduled on a GPU. Run live calls the lookup service.
        return create_server(
            service,
            public_space=True,
            schedule=spaces.GPU(duration=GPU_SECONDS),
            live=lookup_client(root),
        )

    from app import create_server, make_service

    if mode == "supabase":
        from repair_assistant.ui import RuntimeUnavailable, UIService

        def examples_only(*_):
            raise RuntimeUnavailable

        service = UIService(root, examples_only, fixture=False)
        return create_server(
            service, public_space=True, live=lookup_client(root), examples_only=True
        )
    return create_server(make_service(root=root), public_space=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="validate the bundle and startup settings"
    )
    parser.add_argument("--port", type=int, default=7860, help="loopback port")
    args = parser.parse_args()
    try:
        mode = deployment_mode(os.environ, linux=sys.platform == "linux")
        verify_bundle(ROOT)
        if args.check:
            print(f"Bundle verified ({mode}).")
            return 0
        for variable in ("HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
            os.environ[variable] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        server = build_server(ROOT, mode)
    except StartupError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception:
        print(
            "Workspace initialization failed. Check the pinned packages and hosted model availability.",
            file=sys.stderr,
        )
        return 1

    import uvicorn

    on_space = "SPACE_ID" in os.environ
    uvicorn.run(
        server,
        host="0.0.0.0" if on_space else "127.0.0.1",
        port=7860 if on_space else args.port,
        access_log=False,
        log_level="warning",
        proxy_headers=False,
        timeout_keep_alive=5,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
