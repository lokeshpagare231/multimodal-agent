from app.ingestion.url_detect import find_urls
from app.schemas import ExtractedInput


def ingest_text(source_id: str, text: str, filename: str | None = None) -> ExtractedInput:
    cleaned = (text or "").strip()
    return ExtractedInput(
        source_id=source_id,
        kind="text",
        filename=filename,
        text=cleaned,
        confidence=None,
        metadata={"chars": len(cleaned)},
        detected_urls=find_urls(cleaned),
    )
