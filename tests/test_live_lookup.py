import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

import pytest

from deploy.make_lookup_bundle import stage_example
from repair_assistant.config import load_config
from repair_assistant.image_input import approved_models
from repair_assistant.ingest import load_sources
from repair_assistant.live_lookup import LIVE_EXAMPLES, MAX_RESPONSE, LiveLookup
from repair_assistant.pipeline import answer_question
from repair_assistant.retrieval import Hit, SearchResult
from repair_assistant.ui import FixtureGenerator, evidence_chunks

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "tests/fixtures/lookup_cases.json").read_bytes())
SECRET = "test-only-secret"
X17 = "X17 means the saved destination address differs from the current printer address."


@pytest.fixture(scope="module")
def chunks():
    config = load_config(ROOT)
    return {
        chunk.chunk_id: chunk
        for source in load_sources(ROOT, config)
        if source.status == "approved"
        for chunk in evidence_chunks(ROOT, source, config)
    }


@pytest.fixture
def service():
    """Answer each request from the test's (status, headers, body) or wait for release."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            server.seen.append((self.path, self.headers["Authorization"], body))
            if server.reply is None:
                server.release.wait(timeout=10)
                return
            status, headers, content = server.reply
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.seen, server.reply, server.release = [], None, Event()
    server.url = f"http://127.0.0.1:{server.server_port}/repair-lookup"
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.release.set()
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def answered(chunks, **changes):
    chunk = next(c for c in chunks.values() if c.evidence_key == "synthetic-manual-lark#page=2")
    return {
        "schema_version": 1,
        "mode": "live",
        "example_id": "lark-x17",
        "status": "answered",
        "reason_code": "supported",
        "message": None,
        "claims": [{"text": X17, "evidence_ids": ["CITE-4"]}],
        "evidence": [
            {
                "id": "CITE-4",
                "title": "Lark 220 office printer guide (SYNTHETIC)",
                "source_kind": "synthetic_manual",
                "physical_page": 2,
                "ticket_id": None,
                "passage": chunk.text,
            }
        ],
        **changes,
    }


def ok(body):
    return 200, {"Content-Type": "application/json"}, json.dumps(body).encode()


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_edge_function_cases_match_the_python_pipeline(chunks, case):
    _, question, model = LIVE_EXAMPLES[case["example_id"]]
    staged = stage_example(question, model, list(chunks.values()))["evidence_ids"]
    sources = {source.source_id: source for source in load_sources(ROOT, load_config(ROOT))}
    result = answer_question(
        question,
        model,
        retrieve=lambda _, selected: SearchResult(
            run_id="case",
            status="ok",
            index_fingerprint="case",
            device="case",
            duration_ms=0,
            model_id=selected,
            hits=[
                Hit(rank=rank, cosine_similarity=0, chunk=chunks[key])
                for rank, key in enumerate(staged, 1)
            ],
        ),
        generator=FixtureGenerator(case["reply"]),
        models=approved_models(sources.values()),
        sources=sources,
        corpus_fingerprint="case",
        index_fingerprint="case",
    )
    status = "unavailable" if result.status == "error" else result.status
    if result.clarifying_question:
        status = "clarification_needed"
    assert (status, result.reason_code) == (case["status"], case["reason_code"])
    assert [
        {"text": claim.text, "evidence_ids": [c.evidence_id for c in claim.citations]}
        for claim in result.claims
    ] == case["claims"]


def test_adapter_sends_only_the_id_and_renders_approved_evidence(service, chunks):
    live = LiveLookup(ROOT, service.url, SECRET)
    service.reply = ok(answered(chunks))
    card = live.run("lark-x17")
    assert service.seen == [("/repair-lookup", f"Bearer {SECRET}", b'{"example_id": "lark-x17"}')]
    assert ">Answered<" in card and "Live result." in card and X17 in card
    assert "CITE-4 · SYNTHETIC · Physical page 2" in card and "<details>" in card
    assert SECRET not in card and "127.0.0.1" not in card

    empty = {"claims": [], "evidence": []}
    service.reply = ok(
        answered(
            chunks,
            example_id="shared-x17",
            status="clarification_needed",
            message="Which <img src=x> printer & model?",
            **empty,
        )
    )
    card = live.run("shared-x17")
    assert "Clarification needed" in card and 'class="claim"' not in card
    assert "Which &lt;img src=x&gt; printer &amp; model?" in card and "<img" not in card
    service.reply = ok(answered(chunks, status="insufficient_evidence", **empty))
    card = live.run("lark-x17")
    assert "Insufficient evidence" in card and "CITE-" not in card

    assert "Check the live example" in live.run("other")
    assert len(service.seen) == 3


def test_adapter_withholds_responses_that_disagree_with_approved_sources(service, chunks):
    live = LiveLookup(ROOT, service.url, SECRET)
    good = answered(chunks)
    evidence, claim = good["evidence"][0], good["claims"][0]
    mica = next(c for c in chunks.values() if c.evidence_key == "synthetic-manual-mica#page=2")
    definition = mica.text.partition("\n\n")[2].split(". ")[0] + "."
    wrong_model = {
        "evidence": [
            {**evidence, "title": "Mica 410 office printer guide (SYNTHETIC)", "passage": mica.text}
        ],
        "claims": [{**claim, "text": definition}],
    }
    for changes in (
        wrong_model,
        {"evidence": [{**evidence, "passage": evidence["passage"] + " private edit."}]},
        {"evidence": [{**evidence, "physical_page": 3}]},
        {"evidence": [{**evidence, "url": "https://private.example"}]},
        {"evidence": [evidence, evidence]},
        {"evidence": []},
        {"claims": [{**claim, "text": "The private tray holds 250 sheets."}]},
        {"claims": [{**claim, "evidence_ids": ["CITE-4", "CITE-4"]}]},
        {"claims": []},
        {"status": "insufficient_evidence"},
        {"status": "clarification_needed", "claims": [], "evidence": []},
        {"status": "unavailable", "claims": [], "evidence": []},
        {"example_id": "lark-tray-depth"},
        {"mode": "recorded"},
        {"schema_version": 2},
        {"private_debug": "trace"},
    ):
        service.reply = ok({**good, **changes})
        card = live.run("lark-x17")
        assert "Live lookup unavailable" in card, changes
        assert 'class="claim"' not in card and "private" not in card and "CITE-" not in card


def test_adapter_failures_offer_recorded_examples_without_details(service, capsys):
    live = LiveLookup(ROOT, service.url, SECRET, timeout=0.3)
    private = b"private upstream detail"
    for status, headers, body, heading in (
        (401, {}, private, "Live lookup unavailable"),
        (429, {}, private, "Live lookup limit reached"),
        (503, {}, private, "Live lookup unavailable"),
        (302, {"Location": f"{service.url}/elsewhere"}, b"", "Live lookup unavailable"),
        (200, {}, b"{private", "Live lookup unavailable"),
        (200, {}, b" " * (MAX_RESPONSE + 1), "Live lookup unavailable"),
    ):
        service.reply = status, headers, body
        card = live.run("lark-tray-depth")
        assert heading in card and "recorded example" in card
        assert "private" not in card and SECRET not in card
    # One attempt each, and the redirect was not followed with the credential.
    assert [path for path, *_ in service.seen] == ["/repair-lookup"] * 6
    service.reply = None
    assert "Live lookup unavailable" in live.run("lark-tray-depth")
    unreachable = LiveLookup(ROOT, "http://127.0.0.1:1/repair-lookup", SECRET, timeout=3)
    assert "Live lookup unavailable" in unreachable.run("lark-tray-depth")
    output = capsys.readouterr()
    assert SECRET not in output.out + output.err


def test_adapter_configuration_is_optional_but_never_partial_or_plaintext():
    assert LiveLookup.from_env(ROOT, {}) is None
    url = "https://project.example/functions/v1/repair-lookup"
    env = {"REPAIR_LOOKUP_URL": url, "REPAIR_LOOKUP_SECRET": SECRET}
    assert LiveLookup.from_env(ROOT, env).url == url
    for changes in (
        {"REPAIR_LOOKUP_SECRET": ""},
        {"REPAIR_LOOKUP_URL": ""},
        {"REPAIR_LOOKUP_URL": "http://project.example/repair-lookup"},
        {"REPAIR_LOOKUP_URL": "file:///repair-lookup"},
    ):
        with pytest.raises(ValueError) as error:
            LiveLookup.from_env(ROOT, {**env, **changes})
        assert SECRET not in str(error.value)
