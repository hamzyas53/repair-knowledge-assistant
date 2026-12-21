"""Generate the original OCR evaluation labels using Windows fonts and Pillow."""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SEED = 806
FONTS = ("arial.ttf", "consola.ttf", "times.ttf")
LARK, MICA, WREN = "FIC-LARK-220", "FIC-MICA-410", "FIC-WREN-630"
# ID, visible fields, unique model and code or None, font, scale, rotation, blur, gold evidence.
CASES = (
    ("01", "Lark 220", "Q08", LARK, "Q08", 0, 44, 0, 0, "synthetic-manual-lark#page=3"),
    ("02", "Mica 410", "N24", MICA, "N24", 1, 38, 0, 0, "synthetic-manual-mica#page=3"),
    ("03", "Wren 630", "U31", WREN, "U31", 2, 48, 0, 0, "synthetic-manual-wren#page=3"),
    ("04", LARK, "X17", LARK, "X17", 1, 40, 0, 0, None),
    ("05", "Mica 410", "X17", MICA, "X17", 0, 24, 0, 0, None),
    ("06", "Wren 630", "X17", WREN, "X17", 1, 42, -6, 0, None),
    ("07", "Lark 220", "Q08", LARK, "Q08", 2, 44, 7, 0, None),
    ("08", "Mica 410", "N24", MICA, "N24", 1, 33, 0, 1.5, None),
    ("09", "Wren 630", "U31", WREN, "U31", 0, 22, 11, 2.6, None),
    ("10", "Cedar 900", "X17", None, "X17", 1, 39, 0, 0, None),
    ("11", "Lark 220 / Mica 410", "X17", None, "X17", 0, 34, 0, 0, None),
    ("12", "Wren 630", "U31 / X17", WREN, None, 2, 43, 0, 0, None),
    ("13", "Lark 220", None, LARK, None, 0, 38, 0, 0, None),
    ("14", None, None, None, None, 2, 36, 0, 0, None),
)


def main() -> None:
    target = ROOT / "tests/fixtures/ocr"
    target.mkdir(parents=True, exist_ok=True)
    font_dir = Path("C:/Windows/Fonts")
    random = Random(SEED)
    labels = []
    for case_id, model_text, code_text, model, code, family, size, angle, blur, evidence in CASES:
        font = ImageFont.truetype(str(font_dir / FONTS[family]), size)
        shade = random.randint(230, 246)
        bg = (shade, min(shade + 6, 255), min(shade + 10, 255))
        image = Image.new("RGB", (840, 300), bg)
        draw = ImageDraw.Draw(image)
        draw.rounded_rectangle((20, 20, 820, 280), radius=16, fill="white", outline="#607080", width=3)
        draw.text((52, 35), "SYNTHETIC PRINTER STATUS", fill="#334455", font=ImageFont.load_default(26))
        if model_text:
            draw.text((52, 95), f"Model: {model_text}", fill="#161c22", font=font)
        if code_text:
            draw.text((52, 163), f"Error code: {code_text}", fill="#161c22", font=font)
        if angle:
            image = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg)
        if blur:
            image = image.filter(ImageFilter.GaussianBlur(blur))
        filename = f"label-{case_id}.{'jpg' if int(case_id) % 2 == 0 else 'png'}"
        image.save(target / filename)
        labels.append({
            "id": case_id, "image": filename, "sha256": sha256((target / filename).read_bytes()).hexdigest(),
            "printed_model": model_text, "printed_code": code_text, "model": model, "code": code,
            "font": FONTS[family], "font_px": size, "rotation_degrees": angle, "blur_px": blur,
            "expected_evidence": evidence,
        })
    (target / "labels.json").write_bytes((json.dumps({"seed": SEED, "cases": labels}, indent=2) + "\n").encode())
    print(f"Wrote {len(labels)} original labels")


if __name__ == "__main__":
    main()
