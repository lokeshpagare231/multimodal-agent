import io
import os

from app.config import Settings
from app.ingestion.url_detect import find_urls
from app.schemas import ExtractedInput

_DEFAULT_WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def _configure(settings: Settings):
    import pytesseract

    if settings.tesseract_cmd and os.path.exists(settings.tesseract_cmd):
        pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    elif os.path.exists(_DEFAULT_WINDOWS_TESSERACT):
        pytesseract.pytesseract.tesseract_cmd = _DEFAULT_WINDOWS_TESSERACT
    return pytesseract


def _preprocess(data: bytes, min_width: int):
    from PIL import Image, ImageOps

    image = Image.open(io.BytesIO(data))
    image = ImageOps.exif_transpose(image)
    image = image.convert("L")
    if image.width < min_width:
        scale = min_width / image.width
        image = image.resize((min_width, int(image.height * scale)))
    return image


def run_ocr(data: bytes, settings: Settings) -> tuple[str, float | None]:
    pytesseract = _configure(settings)
    image = _preprocess(data, settings.ocr_min_image_width)
    payload = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)

    lines: dict[tuple, list[str]] = {}
    confidences: list[float] = []
    for i in range(len(payload["text"])):
        word = payload["text"][i].strip()
        conf = float(payload["conf"][i])
        if not word or conf < 0:
            continue
        key = (payload["block_num"][i], payload["par_num"][i], payload["line_num"][i])
        lines.setdefault(key, []).append(word)
        confidences.append(conf)

    text = "\n".join(" ".join(words) for _, words in sorted(lines.items()))
    confidence = round(sum(confidences) / len(confidences) / 100, 3) if confidences else None
    return text.strip(), confidence


def ingest_image(
    source_id: str, data: bytes, filename: str | None, settings: Settings
) -> ExtractedInput:
    try:
        text, confidence = run_ocr(data, settings)
        return ExtractedInput(
            source_id=source_id,
            kind="image",
            filename=filename,
            text=text,
            confidence=confidence,
            metadata={"engine": "tesseract", "ocr_used": True, "chars": len(text)},
            detected_urls=find_urls(text),
        )
    except Exception as exc:
        return ExtractedInput(
            source_id=source_id,
            kind="image",
            filename=filename,
            text="",
            confidence=None,
            metadata={"error": f"ocr failed: {exc}"},
        )
