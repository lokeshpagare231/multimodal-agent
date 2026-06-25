from app.config import get_settings
from app.ingestion import pdf_extract
from app.ingestion.pdf_extract import ingest_pdf
from app.ingestion.text_input import ingest_text
from app.ingestion.url_detect import find_urls, is_youtube_url, youtube_video_id


def test_find_urls_basic():
    text = "see https://example.com/page and http://foo.bar/x, also nothing here"
    urls = find_urls(text)
    assert "https://example.com/page" in urls
    assert any(u.startswith("http://foo.bar") for u in urls)


def test_youtube_detection():
    assert is_youtube_url("https://youtu.be/dQw4w9WgXcQ")
    assert is_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert not is_youtube_url("https://example.com")


def test_text_passthrough():
    inp = ingest_text("input_1", "  hello world  ")
    assert inp.kind == "text"
    assert inp.text == "hello world"
    assert inp.confidence is None


def test_pdf_text_extraction(text_pdf_bytes):
    inp = ingest_pdf("input_1", text_pdf_bytes, "notes.pdf", get_settings())
    assert "Action Items" in inp.text
    assert inp.metadata["pages"] == 1
    assert inp.metadata["ocr_used"] is False


def test_pdf_ocr_fallback(monkeypatch):
    import fitz

    doc = fitz.open()
    doc.new_page()
    blank = doc.tobytes()
    doc.close()

    monkeypatch.setattr(pdf_extract, "run_ocr", lambda data, settings: ("RECOVERED TEXT", 0.88))
    inp = ingest_pdf("input_1", blank, "scan.pdf", get_settings())
    assert inp.metadata["ocr_used"] is True
    assert "RECOVERED TEXT" in inp.text
    assert inp.confidence == 0.88


def test_pdf_detects_url_inside():
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(
        fitz.Rect(56, 56, 540, 760),
        "Watch https://www.youtube.com/watch?v=dQw4w9WgXcQ before the meeting.",
        fontsize=12,
    )
    data = doc.tobytes()
    doc.close()
    inp = ingest_pdf("input_1", data, "ref.pdf", get_settings())
    assert any(is_youtube_url(u) for u in inp.detected_urls)
