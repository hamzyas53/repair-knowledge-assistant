from pathlib import Path

import pytest
import test_pipeline
from test_pipeline import X17, FakeGenerator, invoke, result_for, supported

from repair_assistant.ui import (
    EXAMPLES,
    LARK,
    MAX_QUESTION,
    MICA,
    QUESTION,
    RuntimeUnavailable,
    UIService,
    fixture_backend,
    recorded_examples,
    render_answer,
)

ROOT = Path(__file__).resolve().parents[1]
approved = test_pipeline.approved
hits = test_pipeline.hits


@pytest.mark.parametrize("mode", ["dense", "hybrid", "hybrid_rerank"])
def test_fixture_mode_uses_shared_claim_and_source_contract(mode):
    service = UIService(ROOT, fixture_backend(ROOT), fixture=True)
    answered, clarification, abstention = [
        service.lookup(q, model, mode) for _, q, model in EXAMPLES
    ]
    assert "Answered" in answered and "CITE-1" in answered and "CITE-2" in answered
    assert "Physical page 2" in answered and "Lark 220 office printer guide" in answered
    assert "Fictional ticket" in answered and "LARK-06" in answered
    assert (
        "<details>" in answered
        and "Stage timings" not in answered
        and "Ranked evidence" not in answered
    )
    assert "Clarification needed" in clarification and "Which printer model" in clarification
    assert "Insufficient evidence" in abstention and "CITE-" not in abstention
    assert "Example unavailable" in service.lookup("Tell me a story", LARK, mode)


def test_recorded_examples_keep_live_outcomes_and_source_metadata():
    service = UIService(ROOT, lambda *_: pytest.fail("unexpected compute"), fixture=False)
    examples = recorded_examples(ROOT, service.sources)
    assert [(q, model) for _, q, model, _ in examples] == [(q, model) for _, q, model in EXAMPLES]
    answered, clarification, abstention = [card for *_, card in examples]
    assert ">Answered<" in answered and answered.count('class="claim"') == 1
    assert X17 in answered and "CITE-4 · SYNTHETIC · Physical page 2" in answered
    # The page 2 excerpt captured from the deployed revision.
    assert (
        "Model: FIC-LARK-220\nSYNTHETIC\nSection: Queue address mismatch\nCode: X17\n\n"
        f"{X17} Compare the address on the Network Summary with the destination shown in the "
        "computer&#x27;s printer settings.</pre>" in answered
    )
    assert "Source revision 1.0.0" in answered
    assert "Clarification needed" in clarification and "Which printer model" in clarification
    assert "Insufficient evidence" in abstention
    for card in (clarification, abstention):
        assert 'class="claim"' not in card and "CITE-" not in card
    for card in (answered, clarification, abstention):
        assert "Recorded result." in card and "ea27dbb8ae1b29803fc60c84f9e6671adc6844db" in card
        assert "Stage timings" not in card and "Ranked evidence" not in card


@pytest.mark.parametrize(
    ("fake_reply", "heading"),
    [
        (supported("CITE-99"), "Answer withheld"),
        (supported("CITE-1", text="The tray holds 250 sheets."), "Insufficient evidence"),
        (RuntimeError("D:/private/key.txt"), "Lookup failed"),
        (TimeoutError("D:/private/queue"), "Lookup timed out"),
    ],
)
def test_ui_displays_pipeline_failures_without_claims(hits, approved, fake_reply, heading):
    answer = invoke(
        approved,
        hits,
        generator=FakeGenerator(fake_reply),
        question="How deep is the Lark 220 with its trays closed?",
    )
    result = result_for(hits, LARK)
    html = render_answer(answer, result, approved, fixture=True)
    assert heading in html and "private" not in html and "CITE-" not in html
    assert "250 sheets" not in html


def test_render_escapes_model_text_and_rechecks_approved_source(hits, approved):
    hits[0].chunk.text = hits[0].chunk.text.replace(X17, "Check <img> & paper.")
    answer = invoke(
        approved, hits, generator=FakeGenerator(supported("CITE-1", text="Check <img> & paper."))
    )
    result = result_for(hits, LARK)
    html = render_answer(answer, result, approved, fixture=False)
    assert "Check &lt;img&gt; &amp; paper." in html and "<img>" not in html
    assert "Stage timings" in html and "Ranked evidence" in html and "Physical page 2" in html
    assert "href=" not in html
    answer.claims[0].citations[0].url = "https://unverified.example/document"
    with pytest.raises(ValueError, match="citation metadata"):
        render_answer(answer, result, approved, fixture=False)


def test_public_manual_uses_trusted_page_link_and_respects_reproduction(hits, approved):
    chunk = hits[0].chunk
    source = approved[chunk.source_id].model_copy(
        update={
            "source_kind": "public_manual",
            "url": "https://example.com/manual.pdf",
            "redistribution_allowed": False,
        }
    )
    chunk.source_kind = "public_manual"
    chunk.synthetic = False
    approved[chunk.source_id] = source
    answer = invoke(approved, hits[:1])
    result = result_for(hits[:1], LARK)
    rendered = render_answer(answer, result, approved, fixture=False)
    assert 'href="https://example.com/manual.pdf#page=2"' in rendered
    assert "Physical page 2" in rendered and "Passage reproduction is restricted" in rendered
    assert "Compare the address on the Network Summary" not in rendered


@pytest.mark.parametrize(
    ("question", "model", "mode", "message"),
    [
        (" ", LARK, "dense", "Check the question"),
        ("x" * (MAX_QUESTION + 1), LARK, "dense", "Check the question"),
        (QUESTION, "FIC-UNKNOWN", "dense", "Check the printer model"),
        (QUESTION, LARK, "unsupported", "Check the retrieval strategy"),
    ],
)
def test_validation_stops_before_compute(question, model, mode, message):
    service = UIService(ROOT, lambda *_: pytest.fail("unexpected compute"), fixture=False)
    assert message in service.lookup(question, model, mode)


@pytest.mark.parametrize(
    ("error_type", "heading"),
    [
        (RuntimeUnavailable, "Hosted runtime unavailable"),
        (TimeoutError, "Lookup timed out"),
        (AssertionError, "Lookup failed"),
    ],
)
def test_runtime_boundary_hides_diagnostics(error_type, heading):
    def fail(*_):
        raise error_type("D:/private/example")

    service = UIService(ROOT, fail, fixture=False)
    html = service.lookup(QUESTION, LARK, "dense")
    assert heading in html and "D:/private/example" not in html


def test_fixture_ocr_prompts_review_without_retrieval():
    pytest.importorskip("PIL")
    calls = []
    answer = fixture_backend(ROOT)

    def track(*args):
        calls.append(args)
        return answer(*args)

    service = UIService(ROOT, track, fixture=True)
    assert service.read_image("sample") == (
        "Model suggested. Code suggested. Review both fields before searching.",
        MICA,
        "N24",
    )
    assert service.read_image("jpg:%%%")[1:] == (None, "")
    assert service.read_image("too-large")[1:] == (None, "")
    assert "Check the image fields" in service.lookup_code(MICA, "N24 N25", "dense")
    assert calls == []
    assert "N24 means discovery is disabled" in service.lookup_code(MICA, "N24", "dense")
    assert calls == [("What does error code N24 mean?", MICA, "dense")]
