import json
import re
from pathlib import Path
from shutil import copyfile

import pytest

from deploy.make_lookup_bundle import (
    DATA_FILE,
    FUNCTION,
    MANIFEST_FILE,
    build_lookup,
    stage_example,
)
from deploy.space.space import SNAPSHOT_FILES
from repair_assistant.config import load_config
from repair_assistant.generation import SYSTEM_PROMPT
from repair_assistant.ingest import digest, json_bytes, load_sources
from repair_assistant.live_lookup import LIVE_EXAMPLES
from repair_assistant.ui import LARK, MICA, QUESTION, evidence_chunks

ROOT = Path(__file__).resolve().parents[1]
# Update only after reviewing a deliberate change to the corpus, examples or format.
MANIFEST_SHA256 = "230f42babea618629cc9b7a71fd23e795ca64bd7d06fcee685fb6bfd9559c4f3"


@pytest.fixture(scope="module")
def files():
    return build_lookup(ROOT)


@pytest.fixture(scope="module")
def data(files):
    return json.loads(files[DATA_FILE])


@pytest.fixture(scope="module")
def chunks():
    config = load_config(ROOT)
    return [
        chunk
        for source in load_sources(ROOT, config)
        if source.status == "approved"
        for chunk in evidence_chunks(ROOT, source, config)
    ]


def test_export_is_repeatable_and_holds_only_approved_fields(files, data):
    assert build_lookup(ROOT) == files
    assert digest(files[MANIFEST_FILE]) == MANIFEST_SHA256
    for name, content in files.items():
        assert (ROOT / FUNCTION / name).read_bytes() == content, "rerun deploy.make_lookup_bundle"
    assert json.loads(files[MANIFEST_FILE])["files"] == {DATA_FILE: digest(files[DATA_FILE])}
    assert data["system_prompt"] == SYSTEM_PROMPT
    assert set(data) == {"evidence", "examples", "system_prompt"} and set(data["examples"]) == set(
        LIVE_EXAMPLES
    )
    sources = {s.source_id: s for s in load_sources(ROOT, load_config(ROOT))}
    assert len(data["evidence"]) == 72
    for entry in data["evidence"].values():
        assert set(entry) == {
            "source_id",
            "title",
            "revision",
            "source_kind",
            "model_ids",
            "locator",
            "physical_page",
            "ticket_id",
            "error_code",
            "body_start",
            "passage",
        }
        source = sources[entry["source_id"]]
        assert source.status == "approved" and source.source_kind.startswith("synthetic")
        assert (entry["title"], entry["revision"], entry["source_kind"]) == (
            source.title,
            source.revision,
            source.source_kind,
        )
        assert set(entry["model_ids"]) <= set(source.model_ids)
        assert entry["locator"] == (
            entry["ticket_id"] or f"{entry['source_id']}#page={entry['physical_page']}"
        )


def test_examples_keep_model_scoped_ranks_and_flag_the_shared_code(data):
    examples, evidence = data["examples"], data["evidence"]
    assert examples["shared-x17"] == {
        "question": QUESTION,
        "model_id": None,
        "preflight": "ambiguous_model",
        "evidence_ids": [],
    }
    for name in LIVE_EXAMPLES.keys() - {"shared-x17"}:
        ids = examples[name]["evidence_ids"]
        assert len(set(ids)) == len(ids) == 5 and examples[name]["preflight"] is None
        assert all(evidence[key]["model_ids"] == [LARK] for key in ids)
    located = [evidence[key]["locator"] for key in examples["lark-x17"]["evidence_ids"]]
    assert "synthetic-manual-lark#page=2" in located
    first = examples["lark-long-sheet-preview"]["evidence_ids"][0]
    assert evidence[first]["locator"] == "synthetic-manual-lark#page=1"
    assert "correct the document page size" in evidence[first]["passage"]


def test_x17_definitions_stay_distinct_and_survive_stronger_ticket_matches(chunks):
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    for model, page, meaning in (
        (LARK, "synthetic-manual-lark#page=2", "saved destination address differs"),
        (MICA, "synthetic-manual-mica#page=2", "chosen media profile does not match"),
    ):
        staged = [by_id[key] for key in stage_example(QUESTION, model, chunks)["evidence_ids"]]
        manuals = [chunk for chunk in staged if "X17 means" in chunk.text]
        assert [chunk.evidence_key for chunk in manuals] == [page] and meaning in manuals[0].text

    manual = next(c for c in chunks if c.evidence_key == "synthetic-manual-lark#page=2")
    ticket = next(c for c in chunks if c.ticket_id == "LARK-06")
    louder = [
        ticket.model_copy(update={"chunk_id": f"ticket-{n}", "text": "What does X17 mean X17 X17"})
        for n in range(6)
    ]
    staged = stage_example(QUESTION, LARK, [*louder, manual])["evidence_ids"]
    assert staged == ["ticket-0", "ticket-1", "ticket-2", "ticket-3", manual.chunk_id]
    with pytest.raises(ValueError, match="manual definition"):
        stage_example(QUESTION, LARK, louder)
    with pytest.raises(ValueError, match="shared code"):
        stage_example(QUESTION, None, [manual])


@pytest.mark.parametrize("change", ["edited_bytes", "added_source"])
def test_export_fails_closed_outside_the_reviewed_sources(tmp_path, change):
    for name in (*SNAPSHOT_FILES, "data/fingerprints.json"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / name, path)
    if change == "edited_bytes":
        path = tmp_path / "data/synthetic/manuals/lark.json"
        path.write_bytes(path.read_bytes().replace(b"X17 means", b"X17 meant"))
    else:
        # Even a well-formed source with a refreshed freeze needs a reviewed scope change.
        manifest = tmp_path / "data/sources.json"
        extra = tmp_path / "data/synthetic/extra.json"
        copyfile(tmp_path / "data/synthetic/manuals/lark.json", extra)
        sources = json.loads(manifest.read_bytes())
        lark = next(s for s in sources if s["source_id"] == "synthetic-manual-lark")
        sources.append(
            {**lark, "source_id": "unreviewed", "local_path": "data/synthetic/extra.json"}
        )
        manifest.write_bytes(json_bytes(sources))
        freeze = tmp_path / "data/fingerprints.json"
        fingerprints = json.loads(freeze.read_bytes())
        fingerprints["data/sources.json"] = digest(manifest.read_bytes())
        fingerprints["data/synthetic/extra.json"] = digest(extra.read_bytes())
        freeze.write_bytes(json_bytes(fingerprints))
    with pytest.raises(ValueError, match="reviewed"):
        build_lookup(tmp_path)


def test_live_smoke_question_is_not_a_frozen_evaluation_question():
    def words(text):
        return re.findall(r"\w+", text.casefold())

    path = ROOT / load_config(ROOT).questions
    frozen = [json.loads(line)["question"] for line in path.read_bytes().splitlines()]
    assert frozen
    _, smoke, _ = LIVE_EXAMPLES["lark-long-sheet-preview"]
    assert words(smoke) not in [words(question) for question in frozen]
