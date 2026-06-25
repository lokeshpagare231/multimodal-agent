import time

from app.agent.executor import ExecutionOutcome, execute
from app.agent.planner import plan as build_plan
from app.agent.tools.registry import ToolContext, build_registry
from app.agent.trace import TraceCollector
from app.config import Settings
from app.cost.estimator import estimate_plan_cost
from app.llm.base import LLMClient
from app.schemas import ExtractionBundle, Plan, RunResponse

SYNTH_SYSTEM = (
    "Combine the following tool results into one cohesive, text-only answer for the user. "
    "Honor any stated constraints. Do not mention tools or add section headers like 'Tool result'."
)


class Orchestrator:
    def __init__(self, llm: LLMClient, settings: Settings):
        self.llm = llm
        self.settings = settings
        self.registry = build_registry()

    def make_plan(self, query: str, bundle: ExtractionBundle) -> Plan:
        return build_plan(self.llm, self.registry, query, bundle, self.settings)

    def run(
        self,
        query: str,
        bundle: ExtractionBundle,
        trace: TraceCollector | None = None,
    ) -> RunResponse:
        trace = trace or TraceCollector()
        start = time.time()

        plan = self.make_plan(query, bundle)
        trace.add("plan", "Planned approach", detail=_plan_detail(plan))

        if plan.needs_clarification:
            question = (
                plan.clarification_question or "Could you clarify what you would like me to do?"
            )
            trace.add("clarify", "Follow-up question", detail=question)
            return RunResponse(
                status="needs_clarification",
                clarification_question=question,
                extracted=bundle,
                trace=trace.as_list(),
                timings={"total_sec": round(time.time() - start, 2)},
            )

        ctx = ToolContext(self.llm, self.settings, bundle, query)
        outcome = execute(plan, self.registry, ctx, trace, self.settings)
        answer = self._synthesize(query, plan, outcome, trace)

        tokens, cost = estimate_plan_cost(self.llm, self.settings, plan, bundle, query)

        return RunResponse(
            status="completed",
            answer=answer,
            extracted=bundle,
            trace=trace.as_list(),
            estimated_cost_usd=cost,
            timings={"total_sec": round(time.time() - start, 2), "tokens": float(tokens)},
        )

    def _synthesize(
        self,
        query: str,
        plan: Plan,
        outcome: ExecutionOutcome,
        trace: TraceCollector,
    ) -> str:
        if len(outcome.final_outputs) == 1:
            answer = outcome.final_outputs[0][1]
            trace.add(
                "synthesize",
                "Composed final answer",
                detail=f"Returned the output of {outcome.final_outputs[0][0]}.",
            )
        elif len(outcome.final_outputs) > 1:
            answer = self._merge(query, outcome)
            trace.add("synthesize", "Composed final answer", detail="Merged multiple tool results.")
        elif outcome.producer_outputs:
            answer = outcome.producer_outputs[-1][1]
            trace.add(
                "synthesize",
                "Composed final answer",
                detail="Returned extracted/fetched content directly.",
            )
        elif outcome.errors:
            answer = "I couldn't complete the request because a tool failed:\n" + "\n".join(
                f"- {e}" for e in outcome.errors
            )
            trace.add("synthesize", "Tool failure", detail=answer)
        else:
            answer = "I could not produce a result from the given inputs."
            trace.add("synthesize", "No output", detail=answer)

        if outcome.notes:
            note = "\n".join(outcome.notes)
            if note.strip() and note.strip() not in answer:
                answer = f"{note}\n\n{answer}"
        return answer.strip()

    def _merge(self, query: str, outcome: ExecutionOutcome) -> str:
        body = "\n\n".join(text for _, text in outcome.final_outputs)
        user = f"User request: {query}\n\nResults to combine:\n{body}"
        try:
            return self.llm.complete(
                [
                    {"role": "system", "content": SYNTH_SYSTEM},
                    {"role": "user", "content": user},
                ]
            ).strip()
        except Exception:
            return body


def _plan_detail(plan: Plan) -> str:
    if plan.needs_clarification:
        return f"Needs clarification: {plan.clarification_question}"
    if not plan.plan:
        return "No tools selected."
    lines = [f"Goal: {plan.goal_summary}"]
    if plan.constraints:
        lines.append(f"Constraints: {', '.join(plan.constraints)}")
    for i, step in enumerate(plan.plan, 1):
        lines.append(f"{i}. {step.tool} — {step.why}")
    return "\n".join(lines)
