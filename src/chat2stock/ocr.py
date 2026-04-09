from __future__ import annotations

from pathlib import Path

import pandas as pd

from .pipeline import process_messages
from .schemas import RawMessage


def _load_image_for_ocr(image_path: str | Path):
    try:
        from PIL import Image, ImageOps
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("OCR requires Pillow. Install with: pip install -e .[ocr]") from exc

    path = Path(image_path)
    image = Image.open(path).convert("L")
    image = ImageOps.autocontrast(image)
    return image


def ocr_image_text(image_path: str | Path, languages: str = "eng") -> str:
    image = _load_image_for_ocr(image_path)

    try:
        import pytesseract
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("OCR requires pytesseract. Install with: pip install -e .[ocr]") from exc

    try:
        text = pytesseract.image_to_string(image, lang=languages, config="--psm 6")
    except Exception as exc:  # pragma: no cover - environment-specific
        raise RuntimeError(
            "Tesseract OCR engine is unavailable. Install Tesseract and add it to PATH on Windows."
        ) from exc

    return text.strip()


def extract_structured_from_ocr_text(
    raw_text: str,
    message_id: str = "ocr-bill-1",
    source: str = "kacha_bill",
) -> pd.DataFrame:
    message = RawMessage(
        message_id=message_id,
        source=source,
        text=raw_text,
        timestamp=None,
        author="ocr",
    )
    return process_messages([message])


def extract_structured_from_bill_image(
    image_path: str | Path,
    languages: str = "eng",
    message_id: str = "ocr-bill-1",
) -> tuple[pd.DataFrame, str]:
    text = ocr_image_text(image_path, languages=languages)
    structured = extract_structured_from_ocr_text(text, message_id=message_id)
    return structured, text
