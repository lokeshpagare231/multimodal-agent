from app.config import Settings
from app.ingestion.image_ocr import run_ocr
from app.ingestion.url_detect import find_urls
from app.schemas import ExtractedInput


def extract_pdf(data: bytes, settings: Settings) -> tuple[str, float | None, dict]:
    import fitz

    doc = fitz.open(stream=data, filetype="pdf")
    pages_text: list[str] = []
    ocr_confidences: list[float] = []
    ocr_used = False

    for page in doc:
        native = page.get_text().strip()
        if len(native) >= settings.pdf_ocr_text_threshold:
            pages_text.append(native)
            continue

        ocr_used = True
        pix = page.get_pixmap(dpi=200)
        text, confidence = run_ocr(pix.tobytes("png"), settings)
        if confidence is not None:
            ocr_confidences.append(confidence)
        pages_text.append(text)

    page_count = doc.page_count
    doc.close()

    full_text = "\n\n".join(t for t in pages_text if t).strip()
    confidence = round(sum(ocr_confidences) / len(ocr_confidences), 3) if ocr_confidences else None
    metadata = {"pages": page_count, "ocr_used": ocr_used, "chars": len(full_text)}
    return full_text, confidence, metadata


def ingest_pdf(
    source_id: str, data: bytes, filename: str | None, settings: Settings
) -> ExtractedInput:
    try:
        text, confidence, metadata = extract_pdf(data, settings)
        return ExtractedInput(
            source_id=source_id,
            kind="pdf",
            filename=filename,
            text=text,
            confidence=confidence,
            metadata=metadata,
            detected_urls=find_urls(text),
        )
    except Exception as exc:
        return ExtractedInput(
            source_id=source_id,
            kind="pdf",
            filename=filename,
            text="",
            confidence=None,
            metadata={"error": f"pdf parse failed: {exc}"},
        )
