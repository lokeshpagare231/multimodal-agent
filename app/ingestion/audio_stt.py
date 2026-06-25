import math
import os
import tempfile
import threading

from app.config import Settings
from app.ingestion.url_detect import find_urls
from app.schemas import ExtractedInput

_model = None
_model_lock = threading.Lock()


def _resolve_device(settings: Settings) -> tuple[str, str]:
    device = settings.whisper_device
    if device == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    if settings.whisper_compute_type != "default":
        compute = settings.whisper_compute_type
    else:
        compute = "float16" if device == "cuda" else "int8"
    return device, compute


def _get_model(settings: Settings):
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is None:
            from faster_whisper import WhisperModel

            device, compute = _resolve_device(settings)
            _model = WhisperModel(settings.whisper_model, device=device, compute_type=compute)
    return _model


def transcribe(data: bytes, suffix: str, settings: Settings) -> tuple[str, float | None, dict]:
    model = _get_model(settings)
    tmp = tempfile.NamedTemporaryFile(suffix=suffix or ".audio", delete=False)
    try:
        tmp.write(data)
        tmp.close()
        segments, info = model.transcribe(tmp.name, beam_size=5, vad_filter=True)

        parts: list[str] = []
        weighted = 0.0
        total = 0.0
        for seg in segments:
            parts.append(seg.text.strip())
            dur = max(seg.end - seg.start, 0.01)
            prob = math.exp(seg.avg_logprob)
            speech = max(0.0, 1.0 - seg.no_speech_prob)
            weighted += dur * prob * speech
            total += dur

        text = " ".join(p for p in parts if p).strip()
        confidence = round(min(1.0, max(0.0, weighted / total)), 3) if total else None
        metadata = {
            "duration_sec": round(info.duration, 1),
            "language": info.language,
            "model": settings.whisper_model,
        }
        return text, confidence, metadata
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def ingest_audio(
    source_id: str, data: bytes, filename: str | None, settings: Settings
) -> ExtractedInput:
    suffix = ""
    if filename and "." in filename:
        suffix = "." + filename.rsplit(".", 1)[1]
    try:
        text, confidence, metadata = transcribe(data, suffix, settings)
        return ExtractedInput(
            source_id=source_id,
            kind="audio",
            filename=filename,
            text=text,
            confidence=confidence,
            metadata=metadata,
            detected_urls=find_urls(text),
        )
    except Exception as exc:
        return ExtractedInput(
            source_id=source_id,
            kind="audio",
            filename=filename,
            text="",
            confidence=None,
            metadata={"error": f"transcription failed: {exc}"},
        )
