"""Shared local demo image & caption builders used by Streamlit, Gradio, and web tests."""

from __future__ import annotations

import io
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def pil_to_png_bytes(img: Image.Image) -> bytes:
    """Encode a PIL image to PNG bytes."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_sample_post(kind: str) -> tuple[bytes, str, str]:
    """Generate a lightweight local demo sample for quick interactive testing."""
    if kind == "spliced_demo":
        rng = np.random.default_rng(7)
        y_g, x_g = np.mgrid[0:224, 0:224]
        arr = np.stack(
            [
                (70 + 0.4 * x_g).clip(0, 255),
                (110 + 0.3 * y_g).clip(0, 255),
                np.full((224, 224), 140.0),
            ],
            axis=-1,
        ).astype(np.uint8)
        buf1 = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf1, format="JPEG", quality=65)
        buf1.seek(0)
        with Image.open(buf1) as base_img:
            spliced = np.array(base_img.convert("RGB"), dtype=np.uint8)
        spliced[40:110, 50:130] = rng.integers(0, 255, size=(70, 80, 3), dtype=np.uint8)
        out = io.BytesIO()
        Image.fromarray(spliced, mode="RGB").save(out, format="JPEG", quality=96)
        return (
            out.getvalue(),
            "demo_spliced.jpg",
            "BREAKING!! SHOCKING COVERUP EXPOSED AT THE PORT!! SHARE NOW!!",
        )

    rng = np.random.default_rng(19)
    y_g, x_g = np.mgrid[0:224, 0:224]
    sky_r = (210 + 0.14 * y_g + rng.normal(0, 1.5, (224, 224))).clip(0, 255)
    sky_g = (225 + 0.10 * y_g + rng.normal(0, 1.5, (224, 224))).clip(0, 255)
    sky_b = (248 - 0.05 * x_g + rng.normal(0, 1.5, (224, 224))).clip(0, 255)
    arr = np.stack([sky_r, sky_g, sky_b], axis=-1).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 140, 224, 224), fill=(52, 118, 76))
    draw.ellipse((150, 25, 195, 70), fill=(240, 196, 72))
    img = img.filter(ImageFilter.GaussianBlur(radius=1.8))
    return (
        pil_to_png_bytes(img),
        "demo_claim.png",
        "NASA and NOAA confirmed that 2023 was the warmest calendar year on record globally since 1880.",
    )
