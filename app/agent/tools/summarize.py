from app.agent.tools._shared import as_str, resolve_text
from app.agent.tools.registry import Tool, ToolContext, ToolResult

NAME = "summarize"
DESCRIPTION = (
    "Summarize text into the required three formats: a one-line summary, exactly three bullet "
    "points, and a five-sentence summary. Use for summarization requests and after fetching a "
    "transcript or article."
)
PARAMETERS = {
    "type": "object",
    "properties": {
        "text": {"type": "string", "description": "Text to summarize; optional if inputs exist"},
        "source_id": {"type": "string"},
    },
}

SYSTEM = (
    "You are a precise summarizer. Read the content and respond with a JSON object containing: "
    '"one_liner" (a single sentence), "bullets" (an array of exactly three short bullet strings), '
    'and "five_sentence" (a summary of exactly five sentences). Base everything strictly on the '
    "provided content."
)


def _format(payload: dict) -> str:
    one_liner = as_str(payload.get("one_liner"), "Summary unavailable.")
    bullets = payload.get("bullets") or []
    if not isinstance(bullets, list):
        bullets = [as_str(bullets)]
    bullets = [as_str(b) for b in bullets if as_str(b)]
    while len(bullets) < 3:
        bullets.append("(not enough detail in the source)")
    bullets = bullets[:3]
    five = as_str(payload.get("five_sentence"), one_liner)

    lines = [one_liner, "", *[f"- {b}" for b in bullets], "", five]
    return "\n".join(lines).strip()


def run(args: dict, ctx: ToolContext) -> ToolResult:
    text = resolve_text(args, ctx)
    if not text:
        return ToolResult(text="There is no content to summarize.", data={"final": True})

    payload = ctx.llm.complete_json(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Content:\n{text}"},
        ]
    )
    formatted = _format(payload)
    return ToolResult(text=formatted, data={"final": True, "raw": payload})


TOOL = Tool(name=NAME, description=DESCRIPTION, parameters=PARAMETERS, handler=run)
