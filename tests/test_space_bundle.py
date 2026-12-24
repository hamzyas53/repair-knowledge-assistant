import importlib.util
import json
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile

import pytest

from deploy.make_space_bundle import SPACE_FILES, build_bundle, public_sources
from deploy.space.space import (
    MANIFEST,
    SNAPSHOT_FILES,
    StartupError,
    deployment_mode,
    verify_bundle,
    worker_backend,
)
from repair_assistant.ingest import digest, json_bytes

ROOT = Path(__file__).resolve().parents[1]
ZERO = {
    "REPAIR_MODE": "live",
    "SPACE_ID": "review-owner/repair-knowledge-assistant",
    "REPAIR_SPACE_ID": "review-owner/repair-knowledge-assistant",
    "ACCELERATOR": "zero",
    "SPACES_ZERO_GPU": "1",
}


def test_review_zip_is_repeatable_and_excludes_local_and_evaluation_files(tmp_path):
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    assert build_bundle(ROOT, first) == build_bundle(ROOT, second)
    assert first.read_bytes() == second.read_bytes()
    with ZipFile(first) as archive:
        assert archive.testzip() is None
        manifest = json.loads(archive.read(MANIFEST))
        assert set(archive.namelist()) == {MANIFEST, *manifest["files"]}
        assert set(SPACE_FILES) <= set(archive.namelist())
        requirements = archive.read("requirements.txt")
        assert b"-r " not in requirements and b"gradio==6.34.0" in requirements
        assert b"spaces==0.52.1" in requirements
        assert b"pydantic==2.12.5" in requirements and b"pydantic==2.14.4" not in requirements
        assert {name for name in archive.namelist() if name.startswith("data/")} == set(
            SNAPSHOT_FILES[1:]
        )
        assert all(
            not name.startswith(("artifacts/", "docs/", "graphify-out/", "tasks/", ".git"))
            for name in archive.namelist()
        )
        assert all(
            not name.endswith((".pdf", ".pt", ".safetensors", ".ipynb"))
            for name in archive.namelist()
        )
        sources = json.loads(archive.read("data/sources.json"))
        assert len(sources) == 4
        for source in sources:
            assert source["redistribution_allowed"] and source["status"] == "approved"
            assert digest(archive.read(source["local_path"])) == source["checksum"]
        extracted = tmp_path / "extracted"
        archive.extractall(extracted)
    verify_bundle(extracted)
    (extracted / "data/synthetic/tickets.jsonl").write_bytes(b"replacement")
    with pytest.raises(StartupError, match="integrity"):
        verify_bundle(extracted)


@pytest.mark.parametrize("change", ["manifest", "license", "checksum", "new_source"])
def test_sources_fail_closed_on_changes_to_reviewed_scope(tmp_path, change):
    for name in (*SNAPSHOT_FILES, "data/fingerprints.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / name, path)
    manifest = tmp_path / "data/sources.json"
    freeze = tmp_path / "data/fingerprints.json"
    sources = json.loads(manifest.read_bytes())
    if change == "manifest":
        manifest.write_bytes(manifest.read_bytes() + b" ")
    elif change == "checksum":
        (tmp_path / "data/synthetic/tickets.jsonl").write_bytes(b"edited")
    else:
        if change == "license":
            sources[0]["redistribution_allowed"] = False
        else:
            sources[0]["local_path"] = "data/raw/unknown.json"
        manifest.write_bytes(json_bytes(sources))
        fingerprints = json.loads(freeze.read_bytes())
        fingerprints["data/sources.json"] = digest(manifest.read_bytes())
        freeze.write_bytes(json_bytes(fingerprints))
    with pytest.raises(ValueError):
        public_sources(tmp_path)


def test_mode_defaults_to_fixture_and_live_requires_exact_space_identity():
    assert deployment_mode({}, linux=False) == "fixture"
    assert deployment_mode(ZERO, linux=True) == "live"
    supabase = {**ZERO, "REPAIR_MODE": "supabase", "ACCELERATOR": "", "SPACES_ZERO_GPU": ""}
    assert deployment_mode({"REPAIR_MODE": "supabase"}, linux=False) == "supabase"
    assert deployment_mode(supabase, linux=True) == "supabase"
    with pytest.raises(StartupError, match="REPAIR_SPACE_ID"):
        deployment_mode({**supabase, "REPAIR_SPACE_ID": "other/space"}, linux=True)
    for env, linux in (
        (ZERO, False),
        ({**ZERO, "REPAIR_MODE": "fixture"}, True),
        ({**ZERO, "REPAIR_MODE": "typo"}, True),
        ({**ZERO, "ACCELERATOR": "gpu"}, True),
        ({**ZERO, "SPACES_ZERO_GPU": "0"}, True),
        ({**ZERO, "REPAIR_SPACE_ID": "different-owner/different-space"}, True),
        ({"REPAIR_MODE": "live"}, True),
    ):
        with pytest.raises(StartupError):
            deployment_mode(env, linux=linux)


def test_worker_uses_one_session_and_copies_only_known_corpus_files():
    calls = []
    generator = object()

    class Session:
        def __init__(self, root, *, generator):
            files = {
                path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
            }
            assert files == set(SNAPSHOT_FILES)
            assert root != ROOT
            calls.append(generator)

        def answer(self, question, model, mode):
            return (question, mode), None

    answer = worker_backend(ROOT, generator, Session)
    assert answer("first", None, "dense") == (("first", "dense"), None)
    assert answer("second", None, "hybrid") == (("second", "hybrid"), None)
    assert calls == [generator]


@pytest.mark.skipif(importlib.util.find_spec("gradio") is None, reason="requires the UI extra")
def test_public_routes_and_queued_lookup_are_bounded():
    from fastapi.testclient import TestClient

    from app import create_server, create_workspace, make_service
    from repair_assistant.ui import UIService

    scheduled = []

    def schedule(fn):
        scheduled.append(fn)
        return fn

    service = UIService(ROOT, lambda *_: pytest.fail("unexpected model call"), fixture=False)
    workspace = create_workspace(service, public_space=True, schedule=schedule)
    assert len(scheduled) == 1
    assert any(fn.fn is scheduled[0] for fn in workspace.fns.values())
    with TestClient(create_server(make_service(), public_space=True)) as client:
        assert client.get("/healthz").json() == {"status": "ready", "mode": "fixture"}
        assert client.get("/").status_code == 200
        assert client.get("/gradio_api/file=README.md").status_code == 404
        assert client.get("/gradio_api/proxy=example.com").status_code == 404
        assert client.post("/gradio_api/upload").status_code == 404
        assert client.post("/gradio_api/queue/join", content=b"x" * 8193).status_code == 413


def test_supabase_bundle_is_model_free_and_shares_the_reviewed_files(tmp_path):
    zero, supabase = tmp_path / "zero.zip", tmp_path / "supabase.zip"
    build_bundle(ROOT, zero)
    assert build_bundle(ROOT, supabase, "supabase") == build_bundle(ROOT, supabase, "supabase")
    with ZipFile(zero) as first, ZipFile(supabase) as second:
        assert first.namelist() == second.namelist()
        changed = {name for name in first.namelist() if first.read(name) != second.read(name)}
        assert changed == {"README.md", "requirements.txt", MANIFEST}
        requirements = second.read("requirements.txt").decode()
        metadata = second.read("README.md").decode().split("---")[1]
        second.extractall(tmp_path / "extracted")
    verify_bundle(tmp_path / "extracted")
    assert "gradio==6.34.0" in requirements and requirements.count("pydantic==") == 1
    for package in ("torch", "transformers", "spaces", "chromadb", "kernels", "safetensors"):
        assert f"\n{package}" not in requirements
    assert "models:" not in metadata and "preload" not in metadata
    assert "app_file: space.py" in metadata


@pytest.mark.skipif(importlib.util.find_spec("gradio") is None, reason="requires the UI extra")
def test_supabase_server_offers_only_examples_without_model_packages(monkeypatch):
    import sys

    from fastapi.testclient import TestClient

    from deploy.space.space import build_server

    monkeypatch.delenv("REPAIR_LOOKUP_URL", raising=False)
    monkeypatch.delenv("REPAIR_LOOKUP_SECRET", raising=False)
    with TestClient(build_server(ROOT, "supabase")) as client:
        assert client.get("/healthz").json() == {"status": "ready", "mode": "supabase"}
        config = client.get("/config").json()
    shown = {
        item["props"].get("value")
        for item in config["components"]
        if item["type"] == "button" and item["props"].get("visible", True)
    }
    assert {"Clear", "Cited X17 answer", "Shared X17 code", "Undocumented tray depth"} <= shown
    assert "Look up" not in shown and "Run live" not in shown
    assert not {"spaces", "torch", "transformers", "chromadb"}.intersection(sys.modules)
    monkeypatch.setenv("REPAIR_LOOKUP_URL", "http://project.example/lookup")
    monkeypatch.setenv("REPAIR_LOOKUP_SECRET", "private-value")
    with pytest.raises(StartupError, match="HTTPS") as error:
        build_server(ROOT, "supabase")
    assert "private-value" not in str(error.value)


@pytest.mark.skipif(importlib.util.find_spec("gradio") is None, reason="requires the UI extra")
def test_zerogpu_server_schedules_only_the_question_box(monkeypatch):
    import sys
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from deploy.space.space import build_server

    scheduled = []

    def gpu(**_):
        return lambda fn: scheduled.append(fn.__name__) or fn

    generator = SimpleNamespace(warm_weights=lambda: None)
    monkeypatch.setitem(sys.modules, "spaces", SimpleNamespace(GPU=gpu))
    monkeypatch.setattr("repair_assistant.generation.QwenGenerator", lambda _: generator)
    monkeypatch.setenv("REPAIR_LOOKUP_URL", "https://project.example/lookup")
    monkeypatch.setenv("REPAIR_LOOKUP_SECRET", "private-value")
    with TestClient(build_server(ROOT, "live")) as client:
        assert client.get("/healthz").json() == {"status": "ready", "mode": "live"}
        config = client.get("/config")
    assert scheduled == ["lookup"]
    assert "private-value" not in config.text and "project.example" not in config.text
    shown = {
        item["props"].get("value")
        for item in config.json()["components"]
        if item["type"] == "button" and item["props"].get("visible", True)
    }
    assert {"Look up", "Run live", "Cited X17 answer", "X17 on Lark 220"} <= shown
