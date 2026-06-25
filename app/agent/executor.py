import logging
from dataclasses import dataclass, field

from tenacity import retry, stop_after_attempt, wait_exponential

from app.agent.tools.registry import ToolContext, ToolRegistry, ToolResult
from app.agent.trace import TraceCollector
from app.config import Settings
from app.schemas import Plan

logger = logging.getLogger("agent.executor")

FINAL_TOOLS = {
    "summarize",
    "analyze_sentiment",
    "explain_code",
    "conversational_answer",
    "compare_inputs",
}


@dataclass
class ExecutionOutcome:
    final_outputs: list[tuple[str, str]] = field(default_factory=list)
    producer_outputs: list[tuple[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    last_text: str = ""
    fetch_failed: bool = False


def _truncate(text: str, limit: int = 600) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit] + " ..."


def _run_with_retry(handler, args: dict, ctx: ToolContext) -> ToolResult:
    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=0.5, max=4), reraise=True)
    def _call():
        return handler(args, ctx)

    return _call()


def execute(
    plan: Plan,
    registry: ToolRegistry,
    ctx: ToolContext,
    trace: TraceCollector,
    settings: Settings,
) -> ExecutionOutcome:
    outcome = ExecutionOutcome()
    executed: list[str] = []

    for step in plan.plan:
        if len(executed) >= settings.max_agent_steps:
            trace.add("error", "Step limit reached", detail="Stopping to avoid an unbounded loop.")
            break

        tool = registry.get(step.tool)
        if tool is None:
            trace.add("error", f"Unknown tool: {step.tool}", detail="Skipped.")
            continue

        if executed and executed[-1] == step.tool:
            continue

        args = dict(step.args_hint or {})
        with trace.timed("tool_call", f"Call {tool.name}", tool=tool.name) as h:
            h["detail"] = f"why: {step.why}\nargs: {args or '{}'}"

        try:
            result = _run_with_retry(tool.handler, args, ctx)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            logger.exception("tool %s failed", tool.name)
            outcome.errors.append(f"{tool.name}: {message}")
            trace.add("error", f"{tool.name} failed", detail=message, tool=tool.name)
            continue

        executed.append(tool.name)
        trace.add(
            "tool_result",
            f"Result from {tool.name}",
            detail=_truncate(result.text),
            tool=tool.name,
        )

        if result.data.get("ok") is False and tool.name in {
            "fetch_youtube_transcript",
            "fetch_url",
        }:
            outcome.fetch_failed = True
            outcome.notes.append(result.text)
            outcome.producer_outputs.append((tool.name, result.text))
            continue

        if tool.name in FINAL_TOOLS:
            outcome.final_outputs.append((tool.name, result.text))
        else:
            outcome.producer_outputs.append((tool.name, result.text))
        outcome.last_text = result.text

    return outcome
