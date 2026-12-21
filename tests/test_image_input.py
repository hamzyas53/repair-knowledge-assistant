import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter

from repair_assistant.image_input import (
    MAX_BYTES,
    ImageInputError,
    ImageSuggestions,
    OCRWord,
    Suggestion,
    approved_models,
    clean_image,
    confirmed_query,
    extract_image,
    parse_tsv,
)
from repair_assistant.schemas import Source

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"FIC-LARK-220": {"Lark 220"}, "FIC-MICA-410": {"Mica 410"}}


def png(size=(60, 40), *, animated=False):
    image = pytest.importorskip("PIL.Image")
    png_plugin = pytest.importorskip("PIL.PngImagePlugin")
    info = png_plugin.PngInfo()
    info.add_text("Comment", "Metadata to discard")
    frame = image.new("RGBA", size, (10, 20, 30, 0))
    output = BytesIO()
    if animated:
        other = image.new("RGBA", size, (20, 30, 40, 255))
        frame.save(output, "PNG", pnginfo=info, save_all=True, append_images=[other])
    else:
        frame.save(output, "PNG", pnginfo=info)
    return output.getvalue()


def words(*lines):
    return [OCRWord(text, confidence, (1, 1, 1, index))
            for index, line in enumerate(lines) for text, confidence in line]


@pytest.mark.parametrize(("name", "data", "message"), [
    ("../label.png", b"x", "folder path"),
    (r"C:\private\label.png", b"x", "folder path"),
    ("label.gif", b"x", "PNG or JPEG"),
    ("label.png", b"", "non-empty"),
    ("label.jpg", b"bad", "fresh PNG or JPEG"),
])
def test_rejects_invalid_uploads(name, data, message):
    pytest.importorskip("PIL")
    with pytest.raises(ImageInputError, match=message):
        clean_image(data, name)


def test_rejects_oversize_bytes():
    with pytest.raises(ImageInputError, match="5 MiB"):
        clean_image(b"0" * (MAX_BYTES + 1), "label.png")


def test_checks_decoded_dimensions_format_corruption_and_animation(monkeypatch):
    data = png()
    with pytest.raises(ImageInputError, match="extension"):
        clean_image(data, "label.jpg")
    with pytest.raises(ImageInputError, match="fresh PNG"):
        clean_image(data[:-22], "label.png")
    with pytest.raises(ImageInputError, match="single-frame"):
        clean_image(png(animated=True), "label.png")
    monkeypatch.setattr("repair_assistant.image_input.MAX_PIXELS", 1000)
    with pytest.raises(ImageInputError, match="12 megapixels"):
        clean_image(data, "label.png")
    image = pytest.importorskip("PIL.Image")
    monkeypatch.setattr(image, "MAX_IMAGE_PIXELS", 1000)
    with pytest.raises(ImageInputError, match="12 megapixels"):
        clean_image(data, "label.png")


def test_fake_ocr_only_receives_clean_pixels_and_proposes_exact_values():
    data = png()

    def ocr(clean):
        image = pytest.importorskip("PIL.Image")
        with image.open(BytesIO(clean)) as loaded:
            assert loaded.mode == "RGB"
            assert not loaded.info and not loaded.getexif()
            assert loaded.getpixel((0, 0)) == (255, 255, 255)
        return words([("Model:", 98), ("Lark", 95), ("220", 99)], [("Code:", 97), ("Q08", 92)])

    result = extract_image(data, "label.PNG", MODELS, ocr)
    assert result.model.value == "FIC-LARK-220" and result.code.value == "Q08"


def test_jpeg_applies_orientation_and_discards_exif():
    image = pytest.importorskip("PIL.Image")
    label = image.new("RGB", (40, 20), "white")
    exif = image.Exif()
    exif[274] = 6
    exif[270] = "Original label metadata"
    data = BytesIO()
    label.save(data, "JPEG", exif=exif)
    with image.open(BytesIO(clean_image(data.getvalue(), "label.jpeg"))) as clean:
        assert clean.size == (20, 40)
        assert not clean.info and not clean.getexif()


def test_uncertain_ambiguous_and_missing_fields_are_not_prefilled():
    data = png()
    uncertain = words([("Lark", 95), ("220", 50)], [("ERROR", 96), ("X17", 44)])
    result = extract_image(data, "label.png", MODELS, lambda _: uncertain)
    assert result.model.status == result.code.status == "low_confidence"
    assert result.model.value is None and result.code.value is None
    ambiguous = words([("Lark", 94), ("220", 92), ("Mica", 91), ("410", 60)],
                      [("Code:", 89), ("X17", 88), ("/", 89), ("Q08", 90)])
    result = extract_image(data, "label.png", MODELS, lambda _: ambiguous)
    assert result.model.status == result.code.status == "ambiguous"
    assert result.model.candidates == ("FIC-LARK-220", "FIC-MICA-410")
    assert result.code.candidates == ("Q08", "X17")
    unknown = words([("Cedar", 96), ("900", 96)], [("SERIAL", 98), ("X17", 99)])
    result = extract_image(data, "label.png", MODELS, lambda _: unknown)
    assert result.model.status == result.code.status == "missing"


def test_confirmation_is_mandatory_and_accepts_user_edits():
    with pytest.raises(ImageInputError, match="Confirm"):
        confirmed_query("Lark 220", "X17", MODELS, confirmed=False)
    with pytest.raises(ImageInputError, match="approved corpus"):
        confirmed_query("Cedar 900", "X17", MODELS, confirmed=True)
    with pytest.raises(ImageInputError, match="one error code"):
        confirmed_query("Mica 410", "Q08 X17", MODELS, confirmed=True)
    assert confirmed_query(" mica 410 ", " n24 ", MODELS, confirmed=True) == (
        "What does error code N24 mean?", "FIC-MICA-410",
    )


def test_tesseract_tsv_contract_and_corrupt_output():
    header = "level\tpage_num\tblock_num\tpar_num\tline_num\tconf\ttext\n"
    assert parse_tsv(header + "4\t1\t1\t1\t1\t-1\t\n5\t1\t2\t3\t4\t92.5\tX17\n") == [
        OCRWord("X17", 92.5, (1, 2, 3, 4)),
    ]
    with pytest.raises(ImageInputError, match="unreadable"):
        parse_tsv(header + "5\t1\t2\t3\t4\tnan\tX17\n")


def test_synthetic_image_fixture_set_is_frozen_and_uses_only_approved_models():
    fixtures = ROOT / "tests/fixtures/ocr"
    labels = json.loads((fixtures / "labels.json").read_bytes())["cases"]
    models = approved_models(TypeAdapter(list[Source]).validate_json((ROOT / "data/sources.json").read_bytes()))
    assert len(labels) >= 12
    assert len({case["id"] for case in labels}) == len(labels)
    assert {case["model"] for case in labels} == {*models, None}
    assert len({case["font"] for case in labels}) == 3
    for case in labels:
        assert sha256((fixtures / case["image"]).read_bytes()).hexdigest() == case["sha256"]
    assert len([case for case in labels if case["expected_evidence"]]) == 3


def test_benchmark_counts_abstentions_and_only_routes_matching_fixture_fields(monkeypatch):
    pytest.importorskip("PIL")
    from notebooks import image_benchmark

    fixtures = ROOT / "tests/fixtures/ocr"
    labels = json.loads((fixtures / "labels.json").read_bytes())["cases"]
    by_name = {case["image"]: case for case in labels}
    monkeypatch.setattr(image_benchmark.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="tesseract fake"))

    def extract(_data, name, _models):
        case = by_name[name]

        def field(value):
            return Suggestion(status="suggested", value=value) if value else Suggestion(status="missing")

        # Case 02 must abstain even though its evidence target is defined.
        return ImageSuggestions(model=field(case["model"]), code=field(case["code"] if case["id"] != "02" else None))

    monkeypatch.setattr(image_benchmark, "extract_image", extract)
    calls = []

    def ask(question, model, mode):
        calls.append((question, model, mode))
        evidence = {"FIC-LARK-220": "synthetic-manual-lark#page=3"}
        return {"status": "answered", "reason": "supported", "retrieved": [evidence.get(model, "other")]}

    counts = image_benchmark.benchmark(ROOT, fixtures, ask)["counts"]
    assert counts["model_exact"] == 14 and counts["model_exact_labeled"] == 11
    assert counts["code_exact"] == 13 and counts["code_exact_labeled"] == 10
    assert counts["correction_or_abstention"] == 6
    assert (counts["expected_evidence_cases"], counts["evidence_attempted"], counts["evidence_hits"]) == (3, 2, 1)
    assert calls == [
        ("What does error code Q08 mean?", "FIC-LARK-220", "dense"),
        ("What does error code U31 mean?", "FIC-WREN-630", "dense"),
    ]
