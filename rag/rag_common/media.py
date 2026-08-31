"""Shared local-image normalization helpers."""

import base64
from io import BytesIO

from PIL import Image


def encode_image_data_url(image_path: str) -> str:
    """Encode a readable image as an RGB JPEG data URL."""
    with Image.open(image_path) as image:
        if image.mode != "RGB":
            image = image.convert("RGB")
        buffered = BytesIO()
        image.save(buffered, format="JPEG")
    encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"
