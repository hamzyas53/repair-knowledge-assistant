"""Extract reviewable fields from a small synthetic label in a hosted notebook."""

import csv
import os
import re
import subprocess
import sys
import warnings
from collections.abc import Callable, Iterable
from io import BytesIO, StringIO
from pathlib import Path
from typing import Literal, NamedTuple

from pydantic import BaseModel

from repair_assistant.schemas import Source

MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 12_000_000
MIN_CONFIDENCE = 75
TESSERACT_ARGS = ("stdin", "stdout", "-l", "eng", "--oem", "1", "--psm", "6", "tsv")
FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG"}
CODE = re.compile(r"\b[A-Z]{1,3}[0-9]{2,4}\b", re.ASCII)
CODE_LABEL = re.compile(r"\b(?:ERROR(?:\s+CODE)?|CODE)\b\s*[:#-]?\s*", re.ASCII)
FieldStatus = Literal["suggested", "missing", "low_confidence", "ambiguous"]


class ImageInputError(ValueError):
    """An actionable image or OCR error that omits source text and paths."""


class OCRWord(NamedTuple):
    text: str
    confidence: float
    line: tuple[int, int, int, int]


class Suggestion(BaseModel):
    status: FieldStatus
    value: str | None = None
    candidates: tuple[str, ...] = ()


class ImageSuggestions(BaseModel):
    model: Suggestion
    code: Suggestion


def approved_models(sources: Iterable[Source]) -> dict[str, set[str]]:
    models: dict[str, set[str]] = {}
    for source in sources:
        if source.status == "approved":
            for model, aliases in source.model_aliases.items():
                models.setdefault(model, {model}).update(aliases)
    return models


def clean_image(data: bytes, filename: str) -> bytes:
    """Validate and re-encode pixels as a metadata-free, single-frame PNG."""
    if re.search(r"[\\/:\x00-\x1f]", filename):
        raise ImageInputError("Choose a single image file without a folder path.")
    expected = FORMATS.get(Path(filename).suffix.lower())
    if expected is None:
        raise ImageInputError("Choose a PNG or JPEG image.")
    if not 0 < len(data) <= MAX_BYTES:
        raise ImageInputError("Choose a non-empty image no larger than 5 MiB.")
    try:
        from PIL import Image, ImageOps, UnidentifiedImageError
    except ImportError as exc:
        raise ImageInputError("Install the optional Pillow dependency or use typed input.") from exc

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as image:
                if image.format != expected:
                    raise ImageInputError("The image contents must match its filename extension.")
                if image.width * image.height > MAX_PIXELS:
                    raise ImageInputError("Resize the image to at most 12 megapixels.")
                if getattr(image, "n_frames", 1) != 1:
                    raise ImageInputError("Choose a single-frame image.")
                image.verify()
            with Image.open(BytesIO(data), formats=(expected,)) as image:
                pixels = ImageOps.exif_transpose(image).convert("RGBA")
                canvas = Image.new("RGB", pixels.size, "white")
                canvas.paste(pixels, mask=pixels.getchannel("A"))
                output = BytesIO()
                canvas.save(output, format="PNG")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageInputError("Resize the image to at most 12 megapixels.") from exc
    except ImageInputError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageInputError("Could not decode this image. Export a fresh PNG or JPEG.") from exc
    return output.getvalue()


def parse_tsv(tsv: str) -> list[OCRWord]:
    words = []
    try:
        for row in csv.DictReader(StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
            if row["level"] != "5" or not row["text"] or not row["text"].strip():
                continue
            confidence = float(row["conf"])
            if not 0 <= confidence <= 100:
                raise ValueError("invalid word confidence")
            line = (int(row["page_num"]), int(row["block_num"]),
                    int(row["par_num"]), int(row["line_num"]))
            words.append(OCRWord(row["text"].strip(), confidence, line))
    except (KeyError, TypeError, ValueError, csv.Error) as exc:
        raise ImageInputError("OCR produced unreadable results. Enter the fields manually.") from exc
    return words


def tesseract_ocr(png: bytes) -> list[OCRWord]:
    if sys.platform != "linux" or not Path("/kaggle/input").is_dir():
        raise ImageInputError("Run Tesseract in an eligible hosted Kaggle CPU notebook.")
    try:
        result = subprocess.run(
            ["tesseract", *TESSERACT_ARGS], input=png, capture_output=True, timeout=20,
            check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
        return parse_tsv(result.stdout.decode("utf-8"))
    except FileNotFoundError as exc:
        raise ImageInputError("Tesseract is unavailable. Install Tesseract with English data or type the fields.") from exc
    except (OSError, subprocess.SubprocessError, UnicodeDecodeError) as exc:
        raise ImageInputError("OCR failed or timed out. Try a clearer crop or type the fields.") from exc


def alias_key(value: str) -> str:
    return re.sub(r"[\s-]+", " ", value.strip().upper())


def summarize(matches: dict[str, float]) -> Suggestion:
    choices = tuple(sorted(matches))
    if not choices:
        return Suggestion(status="missing")
    if len(choices) > 1:
        return Suggestion(status="ambiguous", candidates=choices)
    value = choices[0]
    if matches[value] < MIN_CONFIDENCE:
        return Suggestion(status="low_confidence", candidates=choices)
    return Suggestion(status="suggested", value=value, candidates=choices)


def record_match(
    matches: dict[str, float],
    value: str,
    match: re.Match[str],
    spans: list[tuple[int, int, float]],
) -> None:
    score = min(conf for start, end, conf in spans if start < match.end() and end > match.start())
    matches[value] = max(matches.get(value, 0), score)


def extract_image(
    data: bytes,
    filename: str,
    models: dict[str, set[str]],
    ocr: Callable[[bytes], Iterable[OCRWord]] = tesseract_ocr,
) -> ImageSuggestions:
    lines: dict[tuple[int, int, int, int], list[OCRWord]] = {}
    for word in ocr(clean_image(data, filename)):
        lines.setdefault(word.line, []).append(word)
    aliases = {
        model: [
            re.compile(r"(?<!\w)" + r"[ -]+".join(map(re.escape, alias_key(alias).split())) + r"(?!\w)")
            for alias in sorted(names | {model}) if alias_key(alias)
        ]
        for model, names in models.items()
    }
    found_models: dict[str, float] = {}
    found_codes: dict[str, float] = {}
    for words in lines.values():
        text = ""
        spans = []
        for word in words:
            token = word.text.upper()
            spans.append((len(text), len(text) + len(token), word.confidence))
            text += token + " "

        for model, patterns in aliases.items():
            for pattern in patterns:
                for match in pattern.finditer(text):
                    record_match(found_models, model, match, spans)
        label = CODE_LABEL.search(text)
        if label:
            for match in CODE.finditer(text, label.end()):
                record_match(found_codes, match[0], match, spans)
    return ImageSuggestions(model=summarize(found_models), code=summarize(found_codes))


def confirmed_query(
    model: str, code: str, models: dict[str, set[str]], *, confirmed: bool,
) -> tuple[str, str]:
    if confirmed is not True:
        raise ImageInputError("Confirm the edited model and error code before searching.")
    key = alias_key(model)
    matches = [name for name, aliases in models.items() if key in {alias_key(a) for a in aliases | {name}}]
    if len(matches) != 1:
        raise ImageInputError("Enter one printer model from the approved corpus.")
    code = code.strip().upper()
    if not CODE.fullmatch(code):
        raise ImageInputError("Enter one error code as printed, for example X17.")
    return f"What does error code {code} mean?", matches[0]
