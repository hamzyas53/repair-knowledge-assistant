import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

import pytest
import test_pipeline
from test_pipeline import FakeGenerator, invoke, result_for, supported

from repair_assistant.ui import MAX_IMAGE_PAYLOAD, UIService

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("gradio") is None,
    reason="requires the optional UI extra",
)
MIN_TARGET = 44 - 0.01  # Chrome reports 44 px boxes with float rounding.
approved = test_pipeline.approved
hits = test_pipeline.hits


@pytest.fixture
def serve():
    import uvicorn

    from app import create_server

    servers = []

    def start(service, **options):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(create_server(service, **options), log_level="error", access_log=False)
        )
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        servers.append((server, thread, sock))
        thread.start()
        deadline = monotonic() + 15
        while not server.started and thread.is_alive() and monotonic() < deadline:
            sleep(0.02)
        assert server.started, "loopback server did not start"
        return f"http://127.0.0.1:{port}"

    yield start
    for server, thread, sock in reversed(servers):
        server.should_exit = True
        thread.join(timeout=10)
        sock.close()


@pytest.fixture
def chrome():
    if "REPAIR_UI_BROWSER" not in os.environ:
        pytest.skip("set REPAIR_UI_BROWSER to a locally installed Chromium channel, e.g. chrome")
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as runner:
        browser = runner.chromium.launch(channel=os.environ["REPAIR_UI_BROWSER"])
        yield browser
        browser.close()


def test_transport_bounds_and_no_local_models():
    import sys

    from fastapi.testclient import TestClient

    from app import create_server, make_service
    from repair_assistant.ui import LARK, QUESTION

    assert "Hosted runtime unavailable" in make_service("live").lookup(QUESTION, LARK, "dense")
    assert not {"torch", "transformers", "sentence_transformers", "chromadb"}.intersection(
        sys.modules
    )
    with TestClient(create_server(make_service())) as client:
        assert client.get("/").status_code == 200
        assert client.post("/gradio_api/upload").status_code == 404
        assert (
            client.post(
                "/gradio_api/queue/join",
                content=b"x",
                headers={"Content-Length": str(MAX_IMAGE_PAYLOAD + 4097)},
            ).status_code
            == 413
        )


def test_hosted_deadline_does_not_admit_overlapping_inference(monkeypatch):
    from app import HostedBackend
    from repair_assistant.ui import LARK, QUESTION

    backend = HostedBackend(Path("/kaggle/working"), timeout=0.01)
    backend.root = Path("/kaggle/working")
    monkeypatch.setattr("app.on_kaggle", lambda: True)
    release = Event()
    entered = Event()

    def block(*_):
        entered.set()
        assert release.wait(timeout=5)
        return "finished", None

    backend.session = block
    try:
        with pytest.raises(TimeoutError):
            backend(QUESTION, LARK, "dense")
        assert entered.wait(timeout=2)
        pending = backend.pending
        with pytest.raises(TimeoutError):
            backend(QUESTION, LARK, "hybrid")
        assert backend.pending is pending
        release.set()
        pending.result(timeout=2)
        assert backend(QUESTION, LARK, "dense") == ("finished", None)
    finally:
        release.set()
        backend.worker.shutdown()


@pytest.mark.browser
def test_fixture_workspace_desktop_mobile_and_keyboard(serve, chrome):
    from playwright.sync_api import expect

    from app import make_service

    url = serve(make_service())
    page = chrome.new_page(viewport={"width": 1440, "height": 960})
    errors = []
    external = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "request",
        lambda request: (
            external.append(request.url)
            if request.url.startswith(("http:", "https:")) and not request.url.startswith(url + "/")
            else None
        ),
    )
    page.goto(url)
    expect(page.get_by_text("Fixture preview", exact=True)).to_be_visible()
    question = page.get_by_role("textbox", name="Question")
    submit = page.get_by_role("button", name="Look up", exact=True)
    heading = page.locator("#result-heading")
    expect(heading).to_have_text("Answer & evidence")
    expect(question).to_be_editable()
    expect(submit).to_be_enabled()
    expect(page.locator("#strategy input")).to_be_visible()
    page.keyboard.press("Tab")
    expect(page.get_by_role("link", name="Skip to lookup")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator("#lookup-heading")).to_be_focused()
    question.focus()
    page.keyboard.press("Tab")
    expect(page.locator("#printer input")).to_be_focused()
    page.keyboard.press("Tab")
    expect(page.locator("#strategy input")).to_be_focused()
    page.keyboard.press("Tab")
    expect(submit).to_be_focused()
    assert submit.evaluate("(button) => getComputedStyle(button).outlineStyle") == "solid"
    page.keyboard.press("Enter")
    expect(heading).to_have_text("Check the question")

    page.get_by_role("button", name="X17 on Lark 220").click()
    expect(question).to_have_value("What does X17 mean?")
    strategy = page.locator("#strategy input")
    strategy.click()
    assert "Hybrid" in page.locator("#strategy").aria_snapshot()
    page.get_by_role("option", name="Hybrid · dense + BM25").click(timeout=5000)
    submit.click()
    expect(heading).to_have_text("Answered")
    expect(page.get_by_text("CITE-1", exact=True)).to_be_visible()
    expect(page.get_by_text("Fictional ticket", exact=True)).to_be_visible()
    page.get_by_text("CITE-1 · SYNTHETIC · Physical page 2", exact=True).click()
    expect(page.get_by_text("Lark 220 office printer guide", exact=False)).to_be_visible()
    assert "Stage timings" not in page.locator("#answer").inner_text()
    desktop = page.locator("#workspace").evaluate(
        "(el) => getComputedStyle(el).gridTemplateColumns.split(' ').length",
    )
    assert desktop == 2
    expect(page.get_by_text("Printer model", exact=True)).to_be_visible()
    assert (
        abs(
            page.locator("#printer").bounding_box()["y"]
            - page.locator("#strategy").bounding_box()["y"]
        )
        < 2
    )

    screenshots = os.environ.get("REPAIR_UI_SCREENSHOTS")
    if screenshots:
        dest = Path(screenshots)
        dest.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=dest / "fixture-desktop.png", full_page=True)
    page.set_viewport_size({"width": 390, "height": 844})
    assert (
        page.locator("#workspace").evaluate(
            "(el) => getComputedStyle(el).gridTemplateColumns.split(' ').length",
        )
        == 1
    )
    for width in (1440, 1024, 820, 768, 320, 390):
        page.set_viewport_size({"width": width, "height": 900})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        for target in (submit, page.get_by_role("button", name="X17 on Lark 220")):
            assert target.bounding_box()["height"] >= MIN_TARGET
    page.set_viewport_size({"width": 390, "height": 844})
    if screenshots:
        page.screenshot(path=dest / "fixture-mobile.png", full_page=True)
    page.get_by_role("link", name="Go to answer").click()
    expect(heading).to_be_focused()

    for example, status in [
        ("Shared error code", "Clarification needed"),
        ("Missing specification", "Insufficient evidence"),
    ]:
        page.get_by_role("button", name=example).click()
        # The examples are queued events and only update the form when they complete.
        expect(question).to_have_value(
            "What does X17 mean?"
            if example == "Shared error code"
            else "How deep is the Lark 220 with its trays closed?"
        )
        expect(page.locator("#printer input")).to_have_value(
            "Unspecified" if example == "Shared error code" else "Lark 220",
        )
        submit.click()
        expect(heading).to_have_text(status)
    page.get_by_text("Read a synthetic label", exact=True).click()
    page.get_by_role("button", name="Read sample label").click()
    expect(page.get_by_role("textbox", name="Error code on label")).to_have_value("N24")
    expect(heading).to_have_text("Insufficient evidence")
    page.get_by_role("button", name="Confirm model and code & look up").click()
    expect(heading).to_have_text("Answered")
    expect(page.locator("#answer .claim")).to_contain_text(
        "N24 means discovery is disabled on this printer."
    )
    page.get_by_role("button", name="Clear", exact=True).click()
    expect(question).to_have_value("")
    expect(heading).to_have_text("Answer & evidence")
    assert errors == []
    assert external == []
    page.close()


@pytest.mark.browser
def test_browser_upload_and_failures_use_injected_pipeline(
    serve, chrome, monkeypatch, approved, hits
):
    from playwright.sync_api import expect

    from app import ROOT
    from repair_assistant.ui import LARK, SAMPLE_IMAGE, fixture_backend, fixture_ocr

    fixture = fixture_backend(ROOT)
    calls = []

    def fake(question, model, mode):
        calls.append(question)
        if question == "Trigger a runtime failure":
            raise RuntimeError("D:/private/diagnostic")
        if question == "Trigger a fake citation":
            answer = invoke(approved, hits, generator=FakeGenerator(supported("CITE-99")))
            return answer, result_for(hits, LARK)
        if question == "How deep is the Lark 220 with its trays closed?":
            reply = supported("CITE-1", text="The printer is 420 mm deep.")
            answer = invoke(approved, hits, generator=FakeGenerator(reply), question=question)
            return answer, result_for(hits, LARK)
        if question == "What does X17 mean?":
            reply = supported("CITE-1", "CITE-2", text="X17 indicates a saved address mismatch.")
            answer = invoke(approved, hits, generator=FakeGenerator(reply), question=question)
            return answer, result_for(hits, LARK)
        return fixture(question, model, mode)

    monkeypatch.setattr("repair_assistant.ui.tesseract_ocr", fixture_ocr)
    page = chrome.new_page()
    page.goto(serve(UIService(ROOT, fake, fixture=False)))
    question = page.get_by_role("textbox", name="Question")
    submit = page.get_by_role("button", name="Look up", exact=True)
    heading = page.locator("#result-heading")
    for prompt, status in [
        ("Trigger a runtime failure", "Lookup failed"),
        ("Trigger a fake citation", "Answer withheld"),
        ("How deep is the Lark 220 with its trays closed?", "Insufficient evidence"),
    ]:
        question.fill(prompt)
        submit.click()
        expect(heading).to_have_text(status)
        assert "D:/private/diagnostic" not in page.locator("#answer").inner_text()
        assert "CITE-99" not in page.locator("#answer").inner_text()
        expect(page.locator("#answer .claim")).to_have_count(0)

    page.get_by_text("Read a synthetic label", exact=True).click()
    file = page.get_by_label("Synthetic label image")
    file.set_input_files({"name": "invalid.jpg", "mimeType": "image/jpeg", "buffer": b"bad"})
    read = page.get_by_role("button", name="Read label", exact=True)
    read.click()
    expect(page.get_by_role("textbox", name="Image review")).to_have_value(
        "Could not decode this image. Export a fresh PNG or JPEG."
    )
    file.set_input_files(ROOT / SAMPLE_IMAGE)
    read.click()
    code = page.get_by_role("textbox", name="Error code on label")
    expect(code).to_have_value("N24")
    assert len(calls) == 3
    code.fill("N24 N25")
    confirm = page.get_by_role("button", name="Confirm model and code & look up")
    confirm.click()
    expect(heading).to_have_text("Check the image fields")
    assert len(calls) == 3
    code.fill("N24")
    confirm.click()
    expect(heading).to_have_text("Answered")
    assert calls[-1] == "What does error code N24 mean?"
    assert file.evaluate("(input) => input.files.length") == 0

    page.get_by_role("button", name="X17 on Lark 220").click()
    expect(question).to_have_value("What does X17 mean?")
    expect(page.locator("#printer input")).to_have_value("Lark 220")
    submit.click()
    expect(heading).to_have_text("Answered")
    expect(page.locator("#answer .claim")).to_have_count(1)
    expect(page.locator("#answer .claim")).to_contain_text(
        "X17 means the saved destination address differs from the current printer address."
    )
    citation = page.locator("#answer .evidence summary")
    expect(citation).to_have_count(1)
    expect(citation).to_contain_text("Physical page 2")
    citation.click()
    expect(page.locator("#answer .evidence pre")).to_be_visible()
    page.close()


@pytest.mark.browser
def test_recorded_examples_work_while_the_live_backend_is_stuck(serve, chrome):
    from playwright.sync_api import expect

    from app import ROOT

    entered, release = Event(), Event()

    def stuck(*_):
        entered.set()
        release.wait(timeout=60)
        raise RuntimeError

    url = serve(UIService(ROOT, stuck, fixture=False))
    page = chrome.new_page(viewport={"width": 1440, "height": 960})
    errors, external = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "request",
        lambda request: (
            external.append(request.url)
            if request.url.startswith(("http:", "https:")) and not request.url.startswith(url + "/")
            else None
        ),
    )
    screenshots = os.environ.get("REPAIR_UI_SCREENSHOTS")
    try:
        page.goto(url)
        question = page.get_by_role("textbox", name="Question")
        heading = page.locator("#result-heading")
        claims = page.locator("#answer .claim")
        expect(question).to_be_editable()
        question.fill("Keep the model queue busy")
        page.get_by_role("button", name="Look up", exact=True).click()
        assert entered.wait(timeout=10)

        x17 = page.get_by_role("button", name="Cited X17 answer")
        shared = page.get_by_role("button", name="Shared X17 code")
        depth = page.get_by_role("button", name="Undocumented tray depth")
        x17.focus()
        page.keyboard.press("Tab")
        expect(shared).to_be_focused()
        page.keyboard.press("Tab")
        expect(depth).to_be_focused()
        assert depth.evaluate("(button) => getComputedStyle(button).outlineStyle") == "solid"
        page.keyboard.press("Enter")
        expect(heading).to_have_text("Insufficient evidence")
        expect(question).to_have_value("How deep is the Lark 220 with its trays closed?")
        expect(claims).to_have_count(0)
        page.keyboard.press("Shift+Tab")
        page.keyboard.press("Space")
        expect(heading).to_have_text("Clarification needed")
        expect(page.locator("#answer")).to_contain_text("Which printer model is this for?")
        expect(page.locator("#printer input")).to_have_value("Unspecified")
        expect(claims).to_have_count(0)
        page.keyboard.press("Shift+Tab")
        page.keyboard.press("Enter")
        expect(heading).to_have_text("Answered")
        expect(page.locator("#printer input")).to_have_value("Lark 220")
        expect(claims).to_have_count(1)
        expect(page.locator("#answer .recorded-note")).to_contain_text("Recorded result.")
        summary = page.locator("#answer .evidence summary")
        excerpt = page.locator("#answer .evidence pre")
        expect(summary).to_contain_text("Physical page 2")
        expect(excerpt).to_be_hidden()
        page.locator("#answer .recorded-note a").focus()
        page.keyboard.press("Tab")
        expect(summary).to_be_focused()
        assert summary.evaluate("(el) => getComputedStyle(el).outlineStyle") == "solid"
        page.keyboard.press("Enter")
        expect(excerpt).to_be_visible()
        expect(excerpt).to_contain_text("Compare the address on the Network Summary")
        if screenshots:
            page.screenshot(path=Path(screenshots) / "recorded-desktop.png", full_page=True)

        for width in (390, 320):
            page.set_viewport_size({"width": width, "height": 844})
            for button, status in (
                (shared, "Clarification needed"),
                (depth, "Insufficient evidence"),
                (x17, "Answered"),
            ):
                assert button.bounding_box()["height"] >= MIN_TARGET
                button.click()
                expect(heading).to_have_text(status)
                expect(heading).to_be_in_viewport()
            summary.click()
            expect(excerpt).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
            if screenshots:
                page.screenshot(path=Path(screenshots) / f"recorded-{width}.png", full_page=True)
        assert not release.is_set()
        assert errors == []
        assert external == []
    finally:
        release.set()
        page.close()


@pytest.fixture
def lookup_service(tmp_path):
    """Run the real Edge Function handler on loopback with scripted provider replies."""
    from app import ROOT

    local = ROOT / ".check-deps/deno/deno.exe"
    deno = shutil.which("deno") or (str(local) if local.is_file() else None)
    if deno is None:
        pytest.skip("requires Deno on PATH or in .check-deps/deno")
    script = tmp_path / "reply.txt"
    process = subprocess.Popen(
        [
            deno,
            "run",
            "--no-remote",
            "--no-prompt",
            "--allow-net=127.0.0.1",
            f"--allow-read={script}",
            str(ROOT / "tests/lookup_mock_server.ts"),
            "browser-test-secret",
            str(script),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        port = int(process.stdout.readline())
        yield f"http://127.0.0.1:{port}/repair-lookup", script, process
    finally:
        process.kill()
        process.wait(timeout=10)
        process.stdout.close()


@pytest.mark.browser
def test_run_live_uses_the_real_function_and_falls_back_to_recorded(serve, chrome, lookup_service):
    from playwright.sync_api import expect

    from app import ROOT, make_service
    from repair_assistant.live_lookup import LIVE_EXAMPLES, LiveLookup

    endpoint, script, process = lookup_service
    live = LiveLookup(ROOT, endpoint, "browser-test-secret")
    url = serve(make_service(), live=live)
    page = chrome.new_page(viewport={"width": 1440, "height": 960})
    errors, external, bodies = [], [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "request",
        lambda request: (
            external.append(request.url)
            if request.url.startswith(("http:", "https:")) and not request.url.startswith(url + "/")
            else bodies.append(request.post_data or "")
        ),
    )
    heading = page.locator("#result-heading")
    answer = page.locator("#answer")
    claims = page.locator("#answer .claim")
    picker = page.locator("#live-example input")
    run = page.get_by_role("button", name="Run live", exact=True)
    recorded = page.get_by_role("button", name="Cited X17 answer")

    def choose(key):
        picker.click()
        page.get_by_role("option", name=LIVE_EXAMPLES[key][0], exact=True).click()

    def reply(text, *ids):
        claim = {"text": text, "evidence_ids": list(ids)}
        script.write_text(
            json.dumps({"status": "answered", "reason_code": "supported", "claims": [claim]}),
            encoding="utf-8",
        )

    page.goto(url)
    expect(run).to_be_enabled()
    expect(picker).to_have_value("X17 on Lark 220")

    # Keyboard: the picker leads to Run live, then the cited passage opens in place.
    reply("X17 <img src=x onerror=alert(1)> is a saved address problem.", "CITE-1")
    picker.focus()
    page.keyboard.press("Tab")
    expect(run).to_be_focused()
    assert run.evaluate("(button) => getComputedStyle(button).outlineStyle") == "solid"
    page.keyboard.press("Enter")
    expect(heading).to_have_text("Answered")
    expect(answer).to_contain_text("Live result.")
    expect(claims).to_have_count(1)
    expect(claims).to_contain_text("X17 means the saved destination address differs")
    expect(page.locator("#answer img")).to_have_count(0)
    summary = page.locator("#answer .evidence summary")
    expect(summary).to_contain_text("CITE-4 · SYNTHETIC · Physical page 2")
    summary.focus()
    page.keyboard.press("Enter")
    expect(page.locator("#answer .evidence pre")).to_be_visible()
    screenshots = os.environ.get("REPAIR_UI_SCREENSHOTS")
    if screenshots:
        page.screenshot(path=Path(screenshots) / "live-mock-desktop.png", full_page=True)

    choose("lark-tray-depth")
    reply("The printer is 420 mm deep with its trays closed.", "CITE-3")
    run.click()
    expect(heading).to_have_text("Insufficient evidence")
    expect(page.get_by_role("textbox", name="Question")).to_have_value(
        "How deep is the Lark 220 with its trays closed?"
    )
    expect(claims).to_have_count(0)
    assert "420" not in answer.inner_text()

    script.unlink()  # The shared code must be settled without a provider reply.
    choose("shared-x17")
    run.click()
    expect(heading).to_have_text("Clarification needed")
    expect(page.locator("#printer input")).to_have_value("Unspecified")
    expect(claims).to_have_count(0)

    for width in (390, 320):
        page.set_viewport_size({"width": width, "height": 844})
        choose("lark-long-sheet-preview")
        reply(
            "If the dialog still previews Letter, correct the document page size "
            "before sending the job.",
            "CITE-1",
        )
        assert run.bounding_box()["height"] >= MIN_TARGET
        run.click()
        expect(heading).to_have_text("Answered")
        expect(heading).to_be_in_viewport()
        expect(summary).to_contain_text("Physical page 1")
        summary.click()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        if screenshots:
            page.screenshot(path=Path(screenshots) / f"live-mock-{width}.png", full_page=True)
        for text, status in (
            ("{private", "Live lookup unavailable"),
            ("rate-limit", "Live lookup limit reached"),
            ("hang", "Live lookup unavailable"),
        ):
            script.write_text(text, encoding="utf-8")
            run.click()
            expect(heading).to_have_text(status, timeout=8000)
            expect(claims).to_have_count(0)
            assert "private" not in answer.inner_text()
            recorded.click()
            expect(heading).to_have_text("Answered")
            expect(answer).to_contain_text("Recorded result.")

    # Opening a recorded example cancels a pending live run instead of being replaced by it.
    script.write_text("hang", encoding="utf-8")
    run.click()
    expect(heading).to_have_text("Looking up documentation")
    recorded.click()
    expect(heading).to_have_text("Answered")
    page.wait_for_timeout(1500)
    expect(answer).to_contain_text("Recorded result.")

    process.kill()
    process.wait(timeout=10)
    run.click()
    expect(heading).to_have_text("Live lookup unavailable", timeout=8000)
    recorded.click()
    expect(answer).to_contain_text("Recorded result.")
    assert "browser-test-secret" not in page.content() + "".join(bodies)
    assert endpoint not in page.content() + "".join(bodies)
    assert errors == []
    assert external == []
    page.close()


@pytest.mark.browser
def test_extracted_supabase_bundle_serves_recorded_and_live_examples(
    chrome, lookup_service, tmp_path
):
    from zipfile import ZipFile

    from playwright.sync_api import expect

    from app import ROOT
    from deploy.make_space_bundle import build_bundle

    endpoint, script, lookup = lookup_service
    root = tmp_path / "space"
    build_bundle(ROOT, tmp_path / "space.zip", "supabase")
    with ZipFile(tmp_path / "space.zip") as archive:
        archive.extractall(root)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {name: value for name, value in os.environ.items() if name != "SPACE_ID"}
    process = subprocess.Popen(
        [sys.executable, "space.py", "--port", str(port)],
        cwd=root,
        env={
            **env,
            "PYTHONPATH": str(root),
            "REPAIR_MODE": "supabase",
            "REPAIR_LOOKUP_URL": endpoint,
            "REPAIR_LOOKUP_SECRET": "browser-test-secret",
        },
    )
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = monotonic() + 30
        while process.poll() is None and monotonic() < deadline:
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    break
            sleep(0.1)
        page = chrome.new_page(viewport={"width": 1440, "height": 960})
        errors, external = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "request",
            lambda request: (
                external.append(request.url)
                if request.url.startswith(("http:", "https:"))
                and not request.url.startswith(url + "/")
                else None
            ),
        )
        assert page.request.get(f"{url}/healthz").json() == {"status": "ready", "mode": "supabase"}
        page.goto(url)
        heading = page.locator("#result-heading")
        claims = page.locator("#answer .claim")
        run = page.get_by_role("button", name="Run live", exact=True)
        recorded = page.get_by_role("button", name="Cited X17 answer")
        question = page.get_by_role("textbox", name="Question")
        expect(page.get_by_text("Recorded and live examples", exact=True)).to_be_visible()
        expect(question).not_to_be_editable()
        for hidden in ("Look up", "X17 on Lark 220", "Read sample label"):
            expect(page.get_by_role("button", name=hidden, exact=True)).to_have_count(0)
        for name, status in (
            ("Shared X17 code", "Clarification needed"),
            ("Undocumented tray depth", "Insufficient evidence"),
            ("Cited X17 answer", "Answered"),
        ):
            page.get_by_role("button", name=name).click()
            expect(heading).to_have_text(status)
        expect(question).to_have_value("What does X17 mean?")

        text = "X17 means the saved destination address differs from the current printer address."
        claim = {"text": text, "evidence_ids": ["CITE-4"]}
        script.write_text(
            json.dumps({"status": "answered", "reason_code": "supported", "claims": [claim]}),
            encoding="utf-8",
        )
        screenshots = os.environ.get("REPAIR_UI_SCREENSHOTS")
        for width in (1440, 390, 320):
            page.set_viewport_size({"width": width, "height": 844})
            recorded.click()
            expect(page.locator("#answer")).to_contain_text("Recorded result.")
            run.click()
            expect(page.locator("#answer")).to_contain_text("Live result.")
            expect(claims).to_contain_text("X17 means the saved destination address differs")
            summary = page.locator("#answer .evidence summary")
            summary.focus()
            page.keyboard.press("Enter")
            expect(page.locator("#answer .evidence pre")).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
            if screenshots:
                page.screenshot(path=Path(screenshots) / f"supabase-{width}.png", full_page=True)
        script.write_text("rate-limit", encoding="utf-8")
        run.click()
        expect(heading).to_have_text("Live lookup limit reached")
        lookup.kill()
        lookup.wait(timeout=10)
        run.click()
        expect(heading).to_have_text("Live lookup unavailable", timeout=8000)
        recorded.click()
        expect(page.locator("#answer")).to_contain_text("Recorded result.")
        assert errors == []
        assert external == []
        page.close()
    finally:
        process.kill()
        process.wait(timeout=10)
