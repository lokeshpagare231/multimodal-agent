import asyncio
import os

from app.config import Settings
from app.ingestion.audio_stt import ingest_audio
from app.ingestion.image_ocr import ingest_image
from app.ingestion.pdf_extract import ingest_pdf
from app.ingestion.text_input import ingest_text
from app.ingestion.url_detect import dedupe_urls
from app.schemas import ExtractedInput, ExtractionBundle

TEXT_EXT = (".txt", ".md", ".csv", ".json", ".log")


class UploadedFile:
    def __init__(self, filename: str, data: bytes, content_type: str | None = None):
        self.filename = filename
        self.data = data
        self.content_type = content_type or ""


def classify(filename: str, content_type: str, settings: Settings) -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext in settings.allowed_image_ext or content_type.startswith("image/"):
        return "image"
    if ext in settings.allowed_pdf_ext or content_type == "application/pdf":
        return "pdf"
    if ext in settings.allowed_audio_ext or content_type.startswith("audio/"):
        return "audio"
    if ext in TEXT_EXT or content_type.startswith("text/"):
        return "text"
    return "unknown"


def _ingest_one(source_id: str, item: UploadedFile, settings: Settings) -> ExtractedInput:
    kind = classify(item.filename, item.content_type, settings)
    if kind == "image":
        return ingest_image(source_id, item.data, item.filename, settings)
    if kind == "pdf":
        return ingest_pdf(source_id, item.data, item.filename, settings)
    if kind == "audio":
        return ingest_audio(source_id, item.data, item.filename, settings)
    if kind == "text":
        return ingest_text(source_id, item.data.decode("utf-8", "ignore"), item.filename)
    return ExtractedInput(
        source_id=source_id,
        kind="text",
        filename=item.filename,
        text="",
        metadata={"error": "unsupported file type"},
    )


async def ingest_files(files: list[UploadedFile], settings: Settings) -> ExtractionBundle:
    tasks = [
        asyncio.to_thread(_ingest_one, f"input_{i + 1}", item, settings)
        for i, item in enumerate(files)
    ]
    inputs = list(await asyncio.gather(*tasks)) if tasks else []
    all_urls: list[str] = []
    for inp in inputs:
        all_urls.extend(inp.detected_urls)
    return ExtractionBundle(inputs=inputs, all_urls=dedupe_urls(all_urls))
