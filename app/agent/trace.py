import time
from contextlib import contextmanager

from app.schemas import StepType, TraceStep


class TraceCollector:
    def __init__(self):
        self.steps: list[TraceStep] = []

    def add(
        self,
        step_type: StepType,
        title: str,
        detail: str = "",
        tool: str | None = None,
        started_at: float | None = None,
        ended_at: float | None = None,
        cost_estimate_usd: float | None = None,
    ) -> TraceStep:
        now = time.time()
        step = TraceStep(
            index=len(self.steps),
            type=step_type,
            title=title,
            detail=detail,
            tool=tool,
            started_at=started_at if started_at is not None else now,
            ended_at=ended_at if ended_at is not None else now,
            cost_estimate_usd=cost_estimate_usd,
        )
        self.steps.append(step)
        return step

    @contextmanager
    def timed(self, step_type: StepType, title: str, tool: str | None = None):
        start = time.time()
        holder: dict[str, str] = {"detail": ""}
        try:
            yield holder
        finally:
            self.add(
                step_type,
                title,
                detail=holder.get("detail", ""),
                tool=tool,
                started_at=start,
                ended_at=time.time(),
            )

    def as_list(self) -> list[TraceStep]:
        return self.steps
