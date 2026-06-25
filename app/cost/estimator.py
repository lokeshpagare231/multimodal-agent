from app.config import Settings
from app.llm.base import LLMClient
from app.schemas import ExtractionBundle, Plan

LLM_TOOLS = {
    "summarize",
    "analyze_sentiment",
    "explain_code",
    "conversational_answer",
    "compare_inputs",
}
ASSUMED_OUTPUT_TOKENS = 300


def estimate_plan_cost(
    llm: LLMClient,
    settings: Settings,
    plan: Plan,
    bundle: ExtractionBundle,
    query: str,
) -> tuple[int, float]:
    context = query + "\n" + "\n".join(i.text for i in bundle.inputs if i.text)
    context_tokens = llm.count_tokens(context)

    llm_calls = 1 + sum(1 for step in plan.plan if step.tool in LLM_TOOLS)
    input_tokens = context_tokens * max(1, llm_calls)
    output_tokens = ASSUMED_OUTPUT_TOKENS * max(1, llm_calls)
    total = input_tokens + output_tokens

    cost = round(total / 1000 * settings.cost_per_1k_tokens, 6)
    return total, cost
