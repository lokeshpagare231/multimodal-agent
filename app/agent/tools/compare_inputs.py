from app.agent.tools._shared import as_str
from app.agent.tools.registry import Tool, ToolContext, ToolResult

NAME = "compare_inputs"
DESCRIPTION = (
    "Compare the content of two or more inputs (for example an audio file and a PDF) to answer a "
    "unified question such as whether they discuss the same topic. Returns a clear verdict and a "
    "comparative analysis."
)
PARAMETERS = {
    "type": "object",
    "properties": {
        "aspect": {"type": "string", "description": "What to compare, e.g. 'topic' or 'tone'"},
    },
}

SYSTEM = (
    "You compare multiple documents. Respond with a JSON object containing: "
    '"verdict" (a short direct answer, e.g. "Yes, both discuss X" or "No"), and '
    '"analysis" (two to four sentences explaining the overlap and differences). '
    "Base your judgement strictly on the provided content."
)

MAX_EACH = 4000


def run(args: dict, ctx: ToolContext) -> ToolResult:
    aspect = (args.get("aspect") or "topic").strip()
    sources = [i for i in ctx.bundle.inputs if i.text]
    if len(sources) < 2:
        return ToolResult(
            text="At least two inputs with content are required to compare.",
            data={"final": True},
        )

    blocks = []
    for inp in sources:
        label = f"{inp.kind}" + (f" ({inp.filename})" if inp.filename else "")
        blocks.append(f"--- {label} ---\n{inp.text[:MAX_EACH]}")
    content = "\n\n".join(blocks)

    payload = ctx.llm.complete_json(
        [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": f"Compare these inputs by {aspect}:\n\n{content}",
            },
        ]
    )

    verdict = as_str(payload.get("verdict"), "Unable to determine.")
    analysis = as_str(payload.get("analysis"), "")
    formatted = f"Verdict: {verdict}"
    if analysis:
        formatted += f"\n\n{analysis}"
    return ToolResult(text=formatted, data={"final": True, "verdict": verdict})


TOOL = Tool(name=NAME, description=DESCRIPTION, parameters=PARAMETERS, handler=run)
