# Architecture

## Overview

The application is a single FastAPI service that serves both the JSON/SSE API and the static chat UI. A request can carry a text query plus any number of image, PDF, and audio files at once. Processing happens in two clearly separated stages.

```mermaid
flowchart TD
    U[Browser chat UI] -->|text + N files| API[FastAPI: /api/run, /api/stream, /api/estimate]
    API --> ING[Ingestion pipeline - always runs]
    subgraph ING [Ingestion pipeline]
      IMG[Image to Tesseract OCR + confidence]
      PDFp[PDF to PyMuPDF text, OCR fallback on scanned pages]
      AUD[Audio to faster-whisper + duration + confidence proxy]
      TXT[Text passthrough]
      URLD[URL / YouTube detection]
    end
    ING --> BUN[ExtractionBundle]
    BUN --> CORE[Agent core]
    subgraph CORE [Agent core]
      PLAN[Planner: JSON plan or one clarifying question]
      EXE[Executor: tool loop, retries, max-steps guard, trace]
      SYN[Synthesizer]
    end
    CORE --> REG[Tool registry]
    CORE --> OUT[Text answer + extracted text + plan trace]
    OUT --> U
    LLM[(Local llama-2-7b GGUF)] --- PLAN
    LLM --- SYN
    LLM --- REG
```

## Stage 1 — Ingestion (deterministic, always runs)

`app/ingestion/router.py` classifies each upload by extension/MIME and dispatches to an extractor, running them concurrently with `asyncio.to_thread`:

- **Image** (`image_ocr.py`): preprocess (grayscale, upscale small images), then `pytesseract.image_to_data`. Text is rebuilt line-by-line from the word boxes so code layout survives; confidence is the mean word confidence ÷ 100.
- **PDF** (`pdf_extract.py`): PyMuPDF `get_text()` per page. Pages whose stripped text is below a threshold are rasterized at 200 DPI and sent through Tesseract; `ocr_used` and a blended confidence are recorded. This detects scanned PDFs without the poppler system dependency.
- **Audio** (`audio_stt.py`): `faster-whisper` transcription with `duration` and a confidence proxy `mean(exp(avg_logprob) · (1 − no_speech_prob))` weighted by segment length.
- **Text**: passthrough, `confidence = None`.
- **URL/YouTube detection** (`url_detect.py`): regex over every input's text populates `detected_urls`, deduped across inputs into `all_urls`. This is what enables cross-input reference resolution.

The stage emits an `ExtractionBundle` of `ExtractedInput` records (text, confidence, metadata, detected URLs). Every extractor degrades gracefully: on failure it returns empty text plus an error note in metadata instead of crashing the request.

## Stage 2 — Agent core (LLM-driven)

1. **Planner** (`planner.py`) sees the query and a compact view of the bundle and returns a JSON plan: `goal_summary`, `constraints`, `needs_clarification`, `clarification_question`, and an ordered `plan` of tool steps with a `why` each. It is told to use the minimum viable sequence. If JSON parsing fails, a deterministic `heuristic_plan` covers the same cases. When `needs_clarification` is true the orchestrator returns immediately and runs no tools.
2. **Executor** (`executor.py`) runs the plan against the tool registry, wrapping each call in a tenacity retry, recording a `TraceStep` for every call and result, skipping redundant repeats, and enforcing a max-steps guard. Producer tools (extract/fetch) feed `scratch`; final tools produce user-facing text. Failed fetches are captured as graceful notes rather than errors.
3. **Synthesizer** (`orchestrator.py`) selects the single final tool output, or merges multiple, and prepends any fallback notes — always returning plain text.

## Tool registry

`agent/tools/registry.py` holds eight tools, each with a name, a description (used in the planner prompt), a JSON parameter schema (used for validation and the function-calling shape), and a handler. The registry is built once per orchestrator and injected into every `ToolContext` together with the `LLMClient`, settings, and the bundle — no globals.

## Explainability

Every run returns the full ordered `TraceStep` list (ingest → plan → tool_call/tool_result per step → synthesize), rendered live in the UI's plan-trace panel. `/api/stream` emits the same steps over SSE as they happen and then streams the answer.

## LLM abstraction

`llm/base.py` defines an `LLMClient` protocol (`complete`, `complete_json`, `stream`, `count_tokens`). `llm/local_client.py` implements it over `llama-cpp-python`, lazily loading the GGUF and using JSON mode for structured planner/tool output. `llm/factory.py` selects the provider from settings, so the model is swappable behind the interface without touching the agent.
