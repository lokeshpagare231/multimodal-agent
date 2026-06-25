---
title: Multimodal Agentic Assistant
emoji: 🧩
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Multimodal Agentic Assistant

**Live URL:** `https://<your-space>.hf.space` — _fill in after the first deploy (see [Deployment](#deployment))._
On Hugging Face Spaces free CPU and on Render free tier the service spins down when idle and cold-starts in ~30–60s, plus a one-time model load. Hit `/health` once to warm it before a demo.

A deployed, agentic application that accepts **text, images, PDFs, and audio together in a single request**, extracts/transcribes every input, figures out the user's goal, and autonomously plans and chains the right tools to answer — entirely on a **local LLM (`llama-2-7b-chat` GGUF) with no external API calls**. If the goal is genuinely ambiguous it asks one short follow-up question and stops. All final outputs are text-only, and the UI shows the extracted text and the agent's plan trace alongside the answer.

## Features mapped to the 8 tasks

| # | Task | Where |
|---|------|-------|
| 1 | Image/PDF text extraction + OCR confidence | `ingestion/image_ocr.py`, `ingestion/pdf_extract.py`, tool `extract_text` |
| 2 | YouTube transcript fetch (or fallback) | tool `fetch_youtube_transcript` |
| 3 | Conversational answering | tool `conversational_answer` |
| 4 | Summarization (1-line + 3 bullets + 5-sentence) | tool `summarize` |
| 5 | Sentiment (label + confidence + justification) | tool `analyze_sentiment` |
| 6 | Code explanation (what it does + bugs + Big-O) | tool `explain_code` |
| 7 | Audio transcription + summary | `ingestion/audio_stt.py` → `summarize` |
| 8 | Cross-input reasoning | tool `compare_inputs`, cross-input URL resolution |

Bonus: pre-execution **cost estimate** (`/api/estimate`), **SSE streaming** (`/api/stream`), and a live **tool-call trace** in the UI.

## Architecture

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
    ING --> BUN[ExtractionBundle: text + metadata + detected URLs]
    BUN --> CORE[Agent core]
    subgraph CORE [Agent core]
      PLAN[Planner: JSON plan or one clarifying question]
      EXE[Executor: tool loop, retries, max-steps guard, trace]
      SYN[Synthesizer: cohesive text-only answer]
    end
    CORE --> REG[Tool registry]
    subgraph REG [Tool registry]
      T1[extract_text]
      T2[fetch_youtube_transcript]
      T3[fetch_url]
      T4[conversational_answer]
      T5[summarize]
      T6[analyze_sentiment]
      T7[explain_code]
      T8[compare_inputs]
    end
    CORE --> OUT[Text answer + extracted text + plan trace]
    OUT --> U
    LLM[(Local llama-2-7b GGUF via llama-cpp-python)] --- PLAN
    LLM --- SYN
    LLM --- REG
```

Two stages are deliberately separated: **ingestion is deterministic and always runs** on every file, while **tools are LLM-selected** and conditional on the goal. See `docs/architecture.md` for the written walkthrough.

## Local setup (Windows)

System dependencies: **Tesseract OCR** and **ffmpeg**.

```powershell
winget install UB-Mannheim.TesseractOCR
winget install Gyan.FFmpeg
```

Python:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # MODEL_PATH already points at the local GGUF
python -m uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000. The first request loads the GGUF (a few seconds) and the first audio request downloads the `faster-whisper medium` weights once.

`.env` highlights:

- `MODEL_PATH` — absolute path to `llama-2-7b-chat.Q4_K_M.gguf`. If the path does not exist the app downloads it from `MODEL_HF_REPO`/`MODEL_HF_FILE`.
- `LLAMA_N_GPU_LAYERS` — set `>0` if you built `llama-cpp-python` with CUDA to offload layers to the GPU.
- `WHISPER_MODEL` — `base` / `small` / `medium`; `WHISPER_DEVICE=auto` uses CUDA when available.
- `TESSERACT_CMD` — only needed if Tesseract is not on the default Windows path.

## LLM provider and Gemini fallback

The app runs the **local GGUF first** and falls back to the **Gemini API only if the local model can't run** (for example on a host where the `llama-cpp-python` binary can't load). Behaviour is driven by `LLM_PROVIDER`:

- `LLM_PROVIDER=local` (default) — local model is primary. If `GEMINI_API_KEY` is set, Gemini is used automatically whenever the local model fails to load or generate; otherwise it stays fully local with no API calls.
- `LLM_PROVIDER=gemini` — use Gemini directly and skip the local model entirely (recommended on small cloud hosts where the 7B can't run).

### Securing the API key

The key is read **only** from the `GEMINI_API_KEY` environment variable — never hardcoded, never logged (it is sent in a request header, not the URL), and never committed.

- **Local:** put it in your `.env` file. `.env` is git-ignored, so it never reaches the repo:
  ```
  GEMINI_API_KEY=your_key_here
  ```
- **Hugging Face Spaces:** Space → **Settings → Variables and secrets → New secret**, name `GEMINI_API_KEY`, paste the key. Secrets are encrypted, injected as env vars at runtime, and never shown in the repo or build logs. Optionally add a **Variable** `LLM_PROVIDER=gemini` to skip the local model.
- **Render / other hosts:** add `GEMINI_API_KEY` as a secret environment variable in the dashboard.

Get a free key at https://aistudio.google.com/apikey. Check `GET /api/diag` to confirm: `gemini_configured` shows whether a key is present (boolean only — the key itself is never returned), and `active_backend` shows whether `primary` (local) or `secondary` (Gemini) answered.

## Using the chat UI

Open the app in a browser (http://localhost:8000 locally, or the Space URL once deployed). The screen has a chat column on the left and a panel with **Plan trace** / **Extracted text** tabs on the right.

1. **Attach inputs.** Click the 📎 button or drag files onto the input box. You can add several at once — any mix of images (JPG/PNG), PDFs, and audio (MP3/WAV/M4A). Each file shows as a chip with a × to remove it.
2. **Type your goal** in the box and press **Enter** (Shift+Enter for a new line) or click **Send**. You can send files with no text, text with no files, or both.
3. **Read the answer.** The agent replies in the chat as plain text. While "Stream output" is on (top-right toggle) the answer streams in word by word.
4. **Inspect the work.** The **Plan trace** tab shows every step in order — extraction, the plan and why each tool was chosen, each tool call/result, and the final synthesis, with per-step timing. The **Extracted text** tab shows the cleaned text per input with its OCR/STT confidence bar, page count, or audio duration.
5. **Answer follow-ups.** If the goal is ambiguous the agent asks one question (pink bubble) and stops. Just type your answer and send — your attached files are kept, so you don't re-upload.
6. **Estimate first (optional).** Click **Estimate** to see the approximate token count and cost of the planned tools before running. The run cost and elapsed time also appear under the box after each answer.

**Things to try:** a PDF + "What are the action items?"; a code screenshot + "Explain"; a PDF containing a YouTube link + "Hit the YT URL in this PDF and summarize it"; an audio file on its own; an audio file + a PDF + "Do they discuss the same topic?".

> First request loads the local 7B model, so it can take a little longer; later requests are quicker. On a hosted free tier, allow for cold start.

## Docker

```bash
docker build -t multimodal-agent .
docker run -p 7860:7860 multimodal-agent
```

The image installs `tesseract-ocr` + `ffmpeg` and pre-downloads the GGUF during the build, so the container is ready on start.

## Deployment

### Hugging Face Spaces (recommended — free, runs the local model, no API keys)

The free CPU Space provides ~16 GB RAM, which fits the 7B GGUF with no external API calls.

1. Create a new **Docker** Space at https://huggingface.co/new-space.
2. Push this repository to it:
   ```bash
   git init && git add . && git commit -m "init"
   git remote add origin https://huggingface.co/spaces/<user>/<space>
   git push origin main
   ```
3. The `README.md` front-matter (`sdk: docker`, `app_port: 7860`) and the `Dockerfile` are picked up automatically. The build downloads the model, then the Space goes live at `https://<user>-<space>.hf.space`.
4. (Optional) In **Settings → Variables and secrets** add `WEBSHARE_PROXY_USERNAME` / `WEBSHARE_PROXY_PASSWORD` (or `PROXY_URL`) to enable real YouTube transcript fetching from the server.
5. Put the resulting URL at the top of this README.

### Render (alternative)

`render.yaml` is a Docker blueprint with `healthCheckPath: /health`. The 7B model needs a paid instance with enough RAM (the 512 MB free tier cannot load it); use a `standard` (or larger) plan. Secrets (`WEBSHARE_PROXY_*`, `PROXY_URL`) are declared `sync: false` and set in the dashboard.

## Usage and sample inputs

Sample inputs are in `samples/` (regenerate with `python scripts/make_samples.py` and the SAPI snippet for audio).

| Scenario | Inputs | Query | Expected |
|----------|--------|-------|----------|
| TC1 — Audio summary | `lecture.wav` | _(none)_ | Transcribes, then 1-line + 3 bullets + 5-sentence summary; duration shown in the extracted panel |
| TC2 — PDF + NL query | `meeting_notes.pdf` | "What are the action items?" | Extracts text, returns only the action items |
| TC3 — Code image | `code_screenshot.png` | "Explain" | OCRs, detects language, explains, flags the O(n²) double-count bug, states Big-O |
| TC4 — Cross-input chain | `pdf_with_youtube_url.pdf` | "Hit the YT URL in this PDF and give me a summary of it" | extract PDF → detect URL → fetch transcript → summarize, no prompting between steps |
| TC5 — Multi-file unified | `topic_audio.wav` + `meeting_notes.pdf` | "Do the audio and the document discuss the same topic?" | Transcribes + parses, compares, returns a verdict + analysis |

**YouTube fallback:** YouTube blocks most cloud/server IPs, so on a hosted deployment `fetch_youtube_transcript` returns a clear fallback message instead of crashing (the assignment allows this). To get real transcripts from the server, set `WEBSHARE_PROXY_USERNAME` + `WEBSHARE_PROXY_PASSWORD` (a Webshare residential proxy) or a generic `PROXY_URL`. Locally it usually works without a proxy.

## Design decisions

- **Local GGUF, zero API calls.** Everything — planning, summaries, sentiment, code review, synthesis — runs through `llama-2-7b-chat` via `llama-cpp-python`. Speech-to-text uses `faster-whisper` locally (a chat model cannot transcribe), so the whole pipeline is offline.
- **Prompt-based JSON planning, not native tool-calling.** A 7B model has weak OpenAI-style function-calling, so the planner emits a constrained JSON plan (llama.cpp grammar / JSON mode) with a deterministic heuristic fallback. This keeps the plan trace and the follow-up-question gate fully first-class and reliable.
- **Two-stage split.** Ingestion is deterministic and always runs (the spec requires showing extracted text for every input); tools are LLM-selected and conditional. This makes multi-tool chaining and cross-input URL resolution explicit and traceable.
- **Tesseract for OCR.** It returns word-level confidence natively, which the rubric requires; PDFs use PyMuPDF and fall back to Tesseract only on pages with no extractable text (handles scanned PDFs without poppler).
- **Graceful YouTube fallback** as a first-class path, since cloud IP blocking is expected.
- **Single-service deploy.** FastAPI serves both the API and the static chat UI, so there is one reproducible container.

## Tests and linting

```bash
python -m pytest -q          # 25 tests, LLM/STT/network mocked
python -m ruff check app tests scripts
python -m black --check app tests scripts
```

The five PDF sample cases live in `tests/test_sample_cases.py` (including the YouTube-failure fallback variant). Live tests that touch the real model/network are marked `@pytest.mark.live` and deselected by default.

## Project structure

```
app/
  main.py            FastAPI routes + static UI mount
  config.py          env-driven settings
  schemas.py         pydantic data contracts
  llm/               LLMClient protocol + local GGUF client + factory
  ingestion/         image OCR, PDF, audio STT, text, URL detection, router
  agent/             orchestrator, planner, executor, trace, tools/
  cost/estimator.py  token + cost estimate (bonus)
  static/index.html  chat UI (streaming, trace, extracted-text panels)
tests/               ingestion, planning, tools, 5 sample cases
docs/architecture.md written architecture walkthrough
```
