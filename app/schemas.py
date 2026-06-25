from typing import Any, Literal

from pydantic import BaseModel, Field

InputKind = Literal["text", "image", "pdf", "audio"]
StepType = Literal["ingest", "plan", "tool_call", "tool_result", "clarify", "synthesize", "error"]
RunStatus = Literal["completed", "needs_clarification", "error"]


class ExtractedInput(BaseModel):
    source_id: str
    kind: InputKind
    filename: str | None = None
    text: str = ""
    confidence: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    detected_urls: list[str] = Field(default_factory=list)


class ExtractionBundle(BaseModel):
    inputs: list[ExtractedInput] = Field(default_factory=list)
    all_urls: list[str] = Field(default_factory=list)


class TraceStep(BaseModel):
    index: int
    type: StepType
    title: str
    detail: str = ""
    tool: str | None = None
    started_at: float = 0.0
    ended_at: float = 0.0
    cost_estimate_usd: float | None = None

    @property
    def duration_ms(self) -> int:
        return int(max(0.0, self.ended_at - self.started_at) * 1000)


class PlanStep(BaseModel):
    tool: str
    why: str = ""
    args_hint: dict[str, Any] = Field(default_factory=dict)


class Plan(BaseModel):
    goal_summary: str = ""
    constraints: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str | None = None
    plan: list[PlanStep] = Field(default_factory=list)


class RunResponse(BaseModel):
    status: RunStatus
    answer: str | None = None
    clarification_question: str | None = None
    extracted: ExtractionBundle
    trace: list[TraceStep] = Field(default_factory=list)
    estimated_cost_usd: float | None = None
    timings: dict[str, float] = Field(default_factory=dict)


class EstimateResponse(BaseModel):
    estimated_cost_usd: float
    estimated_tokens: int
    planned_tools: list[str]
    plan: Plan
    extracted: ExtractionBundle
