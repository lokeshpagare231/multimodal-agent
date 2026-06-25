import asyncio
import json
import logging
import os
import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.agent.orchestrator import Orchestrator
from app.agent.trace import TraceCollector
from app.config import get_settings
from app.cost.estimator import estimate_plan_cost
from app.ingestion.router import UploadedFile, ingest_files
from app.llm.factory import get_llm
from app.schemas import EstimateResponse, ExtractionBundle, RunResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("api")

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Multimodal Agentic Assistant", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@lru_cache
def get_orchestrator() -> Orchestrator:
    return Orchestrator(get_llm(), get_settings())


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/diag")
def diag():
    settings = get_settings()
    info = {
        "provider": settings.llm_provider,
        "model_path": settings.model_path,
        "model_path_exists": os.path.exists(settings.model_path),
        "model_hf_repo": settings.model_hf_repo,
        "whisper_model": settings.whisper_model,
        "gemini_configured": bool(settings.gemini_api_key),
        "gemini_model": settings.gemini_model,
    }
    try:
        llm = get_llm()
        sample = llm.complete(
            [{"role": "user", "content": "Reply with the single word: ok"}], max_tokens=8
        )
        info["llm_ok"] = True
        info["llm_sample"] = sample[:120]
        info["active_backend"] = getattr(llm, "active", "primary")
    except Exception as exc:
        logger.exception("llm diagnostic failed")
        info["llm_ok"] = False
        info["llm_error"] = f"{type(exc).__name__}: {exc}"
    return info


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


async def _collect_uploads(files: list[UploadFile]) -> list[UploadedFile]:
    settings = get_settings()
    if len(files) > settings.max_files:
        raise HTTPException(400, f"Too many files (max {settings.max_files}).")

    uploads: list[UploadedFile] = []
    total = 0
    for f in files:
        data = await f.read()
        total += len(data)
        if total > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(400, f"Upload exceeds {settings.max_upload_mb} MB limit.")
        uploads.append(UploadedFile(f.filename or "file", data, f.content_type))
    return uploads


def _ingest_trace(bundle: ExtractionBundle, trace: TraceCollector):
    for inp in bundle.inputs:
        bits = []
        if inp.confidence is not None:
            bits.append(f"confidence {round(inp.confidence * 100)}%")
        if inp.metadata.get("pages"):
            bits.append(f"{inp.metadata['pages']} page(s)")
        if inp.metadata.get("duration_sec"):
            bits.append(f"{inp.metadata['duration_sec']}s")
        if inp.metadata.get("ocr_used"):
            bits.append("OCR")
        if inp.metadata.get("error"):
            bits.append(f"error: {inp.metadata['error']}")
        if inp.detected_urls:
            bits.append(f"{len(inp.detected_urls)} URL(s)")
        detail = f"{len(inp.text)} chars" + (" — " + ", ".join(bits) if bits else "")
        trace.add(
            "ingest", f"Extracted {inp.kind} ({inp.filename or inp.source_id})", detail=detail
        )


async def _prepare(query: str, files: list[UploadFile]):
    if not (query and query.strip()) and not files:
        raise HTTPException(400, "Provide a query, one or more files, or both.")
    uploads = await _collect_uploads(files)
    bundle = await ingest_files(uploads, get_settings())
    return bundle


@app.post("/api/run", response_model=RunResponse)
async def run(query: str = Form(""), files: list[UploadFile] = File(default=[])):
    bundle = await _prepare(query, files)
    trace = TraceCollector()
    started = time.time()
    _ingest_trace(bundle, trace)

    orchestrator = get_orchestrator()
    response = await asyncio.to_thread(orchestrator.run, query, bundle, trace)
    response.timings["ingest_sec"] = round(time.time() - started, 2)
    return response


@app.post("/api/estimate", response_model=EstimateResponse)
async def estimate(query: str = Form(""), files: list[UploadFile] = File(default=[])):
    bundle = await _prepare(query, files)
    orchestrator = get_orchestrator()
    settings = get_settings()
    plan = await asyncio.to_thread(orchestrator.make_plan, query, bundle)
    tokens, cost = estimate_plan_cost(get_llm(), settings, plan, bundle, query)
    return EstimateResponse(
        estimated_cost_usd=cost,
        estimated_tokens=tokens,
        planned_tools=[s.tool for s in plan.plan],
        plan=plan,
        extracted=bundle,
    )


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@app.post("/api/stream")
async def stream(query: str = Form(""), files: list[UploadFile] = File(default=[])):
    bundle = await _prepare(query, files)
    trace = TraceCollector()
    _ingest_trace(bundle, trace)
    orchestrator = get_orchestrator()

    async def event_source():
        for step in trace.steps:
            yield _sse({"type": "trace", "step": json.loads(step.model_dump_json())})
        sent = len(trace.steps)

        loop = asyncio.get_event_loop()
        future = loop.run_in_executor(None, orchestrator.run, query, bundle, trace)

        while not future.done():
            await asyncio.sleep(0.1)
            while sent < len(trace.steps):
                yield _sse(
                    {"type": "trace", "step": json.loads(trace.steps[sent].model_dump_json())}
                )
                sent += 1
        while sent < len(trace.steps):
            yield _sse({"type": "trace", "step": json.loads(trace.steps[sent].model_dump_json())})
            sent += 1

        response: RunResponse = future.result()
        if response.status == "needs_clarification":
            yield _sse({"type": "clarification", "question": response.clarification_question})
        else:
            for chunk in _chunk(response.answer or ""):
                yield _sse({"type": "token", "text": chunk})
                await asyncio.sleep(0.01)
        yield _sse({"type": "final", "response": json.loads(response.model_dump_json())})

    return StreamingResponse(event_source(), media_type="text/event-stream")


def _chunk(text: str, size: int = 18):
    words = text.split(" ")
    buffer = ""
    for word in words:
        buffer += word + " "
        if len(buffer) >= size:
            yield buffer
            buffer = ""
    if buffer:
        yield buffer


@app.exception_handler(Exception)
async def unhandled(_, exc: Exception):
    logger.exception("unhandled request error")
    return JSONResponse(status_code=500, content={"detail": "Internal error.", "error": str(exc)})
