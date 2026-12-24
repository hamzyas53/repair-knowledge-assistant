"""Phase 9 Gradio workspace. The command-line entry point binds only to loopback."""

import argparse
import os
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Literal

import gradio as gr
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response

from repair_assistant.config import RetrievalMode
from repair_assistant.image_input import MAX_BYTES
from repair_assistant.live_lookup import LIVE_EXAMPLES, LiveLookup
from repair_assistant.pipeline import Answer
from repair_assistant.retrieval import SearchResult
from repair_assistant.ui import (
    EMPTY,
    EXAMPLES,
    MAX_IMAGE_PAYLOAD,
    MAX_QUESTION,
    STRATEGIES,
    WORKING,
    AnswerCall,
    RuntimeUnavailable,
    UIService,
    fixture_backend,
    recorded_examples,
)

ROOT = Path(__file__).resolve().parent
APP_TITLE = "Repair Knowledge Assistant"
QUEUE_SIZE = 4
LIVE_TIMEOUT_SECONDS = 180
UNSPECIFIED = "unspecified"
PRIVATE = {"api_visibility": "private", "concurrency_id": "workspace"}
SHOW_ANSWER = """(...inputs) => {
    if (matchMedia("(max-width: 860px)").matches)
        document.querySelector("#answer").scrollIntoView();
    return inputs;
}"""
Lookup = Callable[[str, str | None, RetrievalMode], Iterator[str]]
LookupDecorator = Callable[[Lookup], Lookup]


def on_kaggle() -> bool:
    return sys.platform == "linux" and Path("/kaggle/input").is_dir()


class HostedBackend:
    """Use the notebook's model session, with one outstanding call even after timeout."""

    def __init__(self, root: Path, timeout: float = LIVE_TIMEOUT_SECONDS) -> None:
        self.root = root.resolve()
        self.timeout = timeout
        self.session: AnswerCall | None = None
        self.pending: Future | None = None
        self.lock = Lock()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="repair-hosted")

    def _run(self, question: str, model: str | None, mode: RetrievalMode):
        if self.session is None:
            try:
                from notebooks.demo_runtime import DemoSession

                self.session = DemoSession(self.root).answer
            except Exception as exc:
                raise RuntimeUnavailable from exc
        return self.session(question, model, mode)

    def __call__(
        self,
        question: str,
        model: str | None,
        mode: RetrievalMode,
    ) -> tuple[Answer, SearchResult | None]:
        if not on_kaggle() or not self.root.is_relative_to(Path("/kaggle/working")):
            raise RuntimeUnavailable
        with self.lock:
            if self.pending is not None and not self.pending.done():
                raise TimeoutError
            job = self.pending = self.worker.submit(self._run, question, model, mode)
        return job.result(timeout=self.timeout)


def make_service(mode: Literal["fixture", "live"] = "fixture", root: Path = ROOT) -> UIService:
    fixture = mode == "fixture"
    return UIService(
        root, fixture_backend(root) if fixture else HostedBackend(root), fixture=fixture
    )


def create_workspace(
    service: UIService,
    *,
    public_space: bool = False,
    schedule: LookupDecorator | None = None,
    live: LiveLookup | None = None,
    examples_only: bool = False,
) -> gr.Blocks:
    if examples_only:
        mode = "Recorded and live examples" if live else "Recorded examples"
        mode_help = "Choose a recorded answer below."
        if live:
            mode_help += " Live runs share a small daily limit."
    elif service.fixture:
        mode = "Fixture preview"
        mode_help = "Try a fixed example to preview a cited answer."
    elif public_space:
        mode = "Live mode · shared ZeroGPU"
        mode_help = "Lookups can take longer while the Space wakes or waits for a GPU."
    else:
        mode = "Live mode · hosted compute required"
        mode_help = "Live lookups require the private notebook runtime."
    image_tools = service.fixture or not public_space
    choices = [
        (sorted(names - {key})[0] if names - {key} else key, key)
        for key, names in service.models.items()
    ]
    choices.sort()

    def lookup(question: str, model: str | None, strategy: RetrievalMode) -> Iterator[str]:
        yield WORKING
        yield service.lookup(question, None if model == UNSPECIFIED else model, strategy)

    def lookup_image(model: str | None, code: str, strategy: RetrievalMode) -> Iterator[str]:
        yield WORKING
        yield service.lookup_code(model, code, strategy)

    def run_live(example_id: str) -> Iterator[tuple[str, str, str]]:
        _, question, model = LIVE_EXAMPLES.get(example_id, ("", "", None))
        yield question, model or UNSPECIFIED, WORKING
        yield question, model or UNSPECIFIED, live.run(example_id)

    with gr.Blocks(title=APP_TITLE, analytics_enabled=False, fill_width=True) as workspace:
        gr.HTML(
            '<a class="skip-link" href="#lookup-heading">Skip to lookup</a>'
            '<header class="masthead hero" data-enter><div class="wrap">'
            '<div class="masthead-bar"><span class="wordmark">'
            f'<span class="brand-mark" aria-hidden="true"></span>{APP_TITLE}</span>'
            f'<span class="runtime-mode">{mode}</span></div>'
            '<div class="masthead-body"><div><h1>Look up printer documentation</h1>'
            "<p>Search synthetic printer manuals and service tickets for cited answers.</p>"
            f'</div><p class="runtime-help">{mode_help}</p></div></div></header>',
            elem_classes="workspace-html",
            apply_default_css=False,
        )
        with gr.Row(elem_id="workspace", elem_classes=["wrap", "app-frame"]):
            with gr.Column(elem_id="lookup-panel"):
                gr.HTML(
                    '<h2 id="lookup-heading" tabindex="-1">Printer question</h2>',
                    elem_classes="workspace-html",
                    apply_default_css=False,
                )
                question = gr.Textbox(
                    label="Question",
                    placeholder="Choose an example below."
                    if examples_only
                    else "What does X17 mean?",
                    interactive=not examples_only,
                    lines=2,
                    max_lines=5,
                    html_attributes=gr.InputHTMLAttributes(autocomplete="off"),
                    elem_id="question",
                    info=None if examples_only else f"Up to {MAX_QUESTION} characters",
                )
                with gr.Row(elem_id="selectors"):
                    model = gr.Dropdown(
                        [("Unspecified", UNSPECIFIED), *choices],
                        value=UNSPECIFIED,
                        label="Printer model",
                        filterable=False,
                        interactive=not examples_only,
                        elem_id="printer",
                    )
                    strategy = gr.Dropdown(
                        list(STRATEGIES),
                        value="dense",
                        label="Retrieval strategy",
                        filterable=False,
                        interactive=True,
                        visible=not examples_only,
                        elem_id="strategy",
                    )
                with gr.Row(elem_classes="actions"):
                    submit = gr.Button(
                        "Look up",
                        variant="primary",
                        elem_id="submit",
                        elem_classes="btn",
                        visible=not examples_only,
                    )
                    clear = gr.Button("Clear", elem_id="clear", elem_classes="btn")
                gr.HTML(
                    '<a class="answer-jump" href="#result-heading">Go to answer '
                    '<span aria-hidden="true">↓</span></a>',
                    elem_classes=["workspace-html", "answer-jump-block"],
                    apply_default_css=False,
                )
                gr.HTML(
                    '<h3>Recorded examples</h3><p class="recorded-note">'
                    "Show answers saved from the live demo. No model runs.</p>",
                    elem_classes="workspace-html",
                    apply_default_css=False,
                )
                with gr.Row(elem_classes="examples"):
                    recorded = [
                        (gr.Button(label, size="sm", elem_classes="btn"), values)
                        for label, *values in recorded_examples(service.root, service.sources)
                    ]
                if live is not None:
                    gr.HTML(
                        '<h3>Live examples</h3><p class="recorded-note">'
                        "Send one fixed question to the lookup service.</p>",
                        elem_classes="workspace-html",
                        apply_default_css=False,
                    )
                    live_example = gr.Dropdown(
                        [(label, key) for key, (label, *_) in LIVE_EXAMPLES.items()],
                        value=next(iter(LIVE_EXAMPLES)),
                        label="Live example",
                        filterable=False,
                        interactive=True,
                        elem_id="live-example",
                    )
                    run = gr.Button("Run live", elem_id="run-live", elem_classes="btn")
                gr.HTML(
                    "<h3>Example questions</h3>",
                    visible=not examples_only,
                    elem_classes="workspace-html",
                    apply_default_css=False,
                )
                with gr.Row(elem_classes="examples", visible=not examples_only):
                    for label, example, sample_model in EXAMPLES:
                        gr.Button(label, size="sm", elem_classes="btn").click(
                            lambda q=example, m=sample_model: (q, m or UNSPECIFIED),
                            outputs=[question, model],
                            **PRIVATE,
                        )
                with gr.Accordion(
                    "Read a synthetic label",
                    open=False,
                    elem_id="image-tools",
                    visible=image_tools,
                ):
                    image_help = (
                        "Use the built-in Mica label to try the OCR review flow with fixed suggestions."
                        if service.fixture
                        else "Choose an original synthetic label. PNG or JPEG, up to 5 MiB and 12 megapixels."
                    )
                    gr.HTML(f"<p>{image_help}</p>", container=False)
                    if not service.fixture and image_tools:
                        gr.HTML(
                            '<label for="label-file">Synthetic label image</label>'
                            '<input type="file" id="label-file" accept=".png,.jpg,.jpeg" '
                            'aria-describedby="image-scope">'
                            '<p id="image-scope">Use synthetic labels without serial numbers or customer data.</p>',
                            container=False,
                        )
                    read = gr.Button(
                        "Read sample label" if service.fixture else "Read label", size="sm"
                    )
                    notice = gr.Textbox(label="Image review", interactive=False)
                    with gr.Row(elem_id="image-fields"):
                        image_model = gr.Dropdown(
                            choices,
                            label="Model on label",
                            filterable=False,
                            interactive=True,
                            value=None,
                        )
                        code = gr.Textbox(
                            label="Error code on label",
                            placeholder="e.g. N24",
                            html_attributes=gr.InputHTMLAttributes(autocomplete="off"),
                        )
                    use_code = gr.Button("Confirm model and code & look up", size="sm")
                gr.HTML(
                    '<p class="privacy-note">Keep private tickets, serial numbers and customer '
                    "information out of the workspace.</p>",
                    elem_classes="workspace-html",
                    apply_default_css=False,
                )
            with gr.Column(elem_id="answer-panel"):
                answer = gr.HTML(
                    EMPTY, elem_id="answer", elem_classes="workspace-html", apply_default_css=False
                )
        gr.on(
            [submit.click, question.submit],
            schedule(lookup) if schedule is not None else lookup,
            [question, model, strategy],
            answer,
            show_progress="minimal",
            **PRIVATE,
        )
        running = None
        if live is not None:
            running = run.click(
                run_live,
                live_example,
                [question, model, answer],
                js=SHOW_ANSWER,
                show_progress="minimal",
                api_visibility="private",
                concurrency_id="live-lookup",
                concurrency_limit=QUEUE_SIZE,
            )
        for button, (example, sample_model, card) in recorded:
            # Skip the queue so a slow or failed live lookup cannot block a recorded result.
            button.click(
                lambda q=example, m=sample_model, c=card: (q, m or UNSPECIFIED, c),
                outputs=[question, model, answer],
                js=SHOW_ANSWER,
                cancels=running,
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )
        clear.click(
            lambda: ("", UNSPECIFIED, "dense", EMPTY, "", None, ""),
            outputs=[question, model, strategy, answer, notice, image_model, code],
            js="""() => {
                const input = document.querySelector("#label-file");
                if (input) input.value = "";
                return [];
            }""",
            cancels=running,
            **PRIVATE,
        )
        if service.fixture:
            read.click(
                lambda: service.read_image("sample"), outputs=[notice, image_model, code], **PRIVATE
            )
        elif image_tools:
            payload = gr.Textbox(visible=False)
            read.click(
                service.read_image,
                payload,
                [notice, image_model, code],
                js="""
                async () => {
                    const input = document.querySelector("#label-file");
                    const file = input.files[0];
                    input.value = "";
                    if (!file) return [""];
                    const ext = file.name.split(".").at(-1).toLowerCase();
                    if (!["png", "jpg", "jpeg"].includes(ext)) return [""];
                    if (file.size > MAX_BYTES) return ["too-large"];
                    const encoded = await new Promise(resolve => {
                        const reader = new FileReader();
                        reader.onerror = () => resolve("");
                        reader.onload = () => resolve(reader.result.split(",")[1]);
                        reader.readAsDataURL(file);
                    });
                    return [ext + ":" + encoded];
                }
                """.replace("MAX_BYTES", str(MAX_BYTES)),
                **PRIVATE,
            )
        if image_tools:
            use_code.click(
                lookup_image,
                [image_model, code, strategy],
                answer,
                show_progress="minimal",
                **PRIVATE,
            )
    return workspace.queue(max_size=QUEUE_SIZE, default_concurrency_limit=1, api_open=False)


def create_server(
    service: UIService,
    *,
    public_space: bool = False,
    schedule: LookupDecorator | None = None,
    live: LiveLookup | None = None,
    examples_only: bool = False,
) -> FastAPI:
    server = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    request_limit = 8192 if public_space else MAX_IMAGE_PAYLOAD + 4096

    @server.get("/healthz")
    def health() -> dict[str, str]:
        if examples_only:
            return {"status": "ready", "mode": "supabase"}
        return {"status": "ready", "mode": "fixture" if service.fixture else "live"}

    @server.middleware("http")
    async def request_bounds(request: Request, call_next):
        path = request.url.path.rstrip("/")
        if path.endswith(("/upload", "/upload_progress")):
            return Response(status_code=404)
        if public_space and path.startswith(
            ("/gradio_api/file", "/gradio_api/proxy", "/file=", "/proxy=")
        ):
            return Response(status_code=404)
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isascii() or not length.isdecimal():
                return Response(status_code=411)
            if len(length) > 8 or int(length) > request_limit:
                return Response(status_code=413)
        return await call_next(request)

    return gr.mount_gradio_app(
        server,
        create_workspace(
            service,
            public_space=public_space,
            schedule=schedule,
            live=live,
            examples_only=examples_only,
        ),
        path="/",
        show_error=False,
        blocked_paths=[str(service.root.resolve())],
        max_file_size=MAX_BYTES,
        css=(ROOT / "ui.css").read_text(encoding="utf-8"),
        footer_links=[],
        run_history=False,
        enable_monitoring=False,
        ssr_mode=False,
        head=(
            '<meta name="page-type" content="software"><meta name="site-kind" content="software">'
            '<meta name="description" content="Look up fictional printer documentation and check cited source passages.">'
            '<meta name="theme-color" content="#0a0d14">'
            f'<meta property="og:title" content="{APP_TITLE}">'
            '<meta property="og:description" content="Search synthetic printer manuals and service tickets.">'
            '<script>document.documentElement.dataset.type = "software";'
            'document.documentElement.classList.add("m-enter");</script>'
        ),
        theme=gr.themes.Base(
            font=("Segoe UI", "system-ui", "sans-serif"),
            font_mono=("Cascadia Mono", "ui-monospace", "monospace"),
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["fixture", "live"], default="fixture")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if on_kaggle():
        parser.error("Use the notebook interface for hosted execution.")
    uvicorn.run(
        create_server(make_service(args.mode), live=LiveLookup.from_env(ROOT, os.environ)),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
