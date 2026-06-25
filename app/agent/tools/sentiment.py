from app.agent.tools._shared import as_str, resolve_text
from app.agent.tools.registry import Tool, ToolContext, ToolResult

NAME = "analyze_sentiment"
DESCRIPTION = (
    "Classify the overall sentiment of text. Returns a label, a confidence between 0 and 1, and a "
    "one-line justification."
)
PARAMETERS = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
        "source_id": {"type": "string"},
    },
}

SYSTEM = (
    "You are a sentiment classifier. Respond with a JSON object containing: "
    '"label" (one of positive, negative, neutral, mixed), "confidence" (a number between 0 and 1), '
    'and "justification" (one short sentence explaining the label).'
)

VALID = {"positive", "negative", "neutral", "mixed"}


def run(args: dict, ctx: ToolContext) -> ToolResult:
    text = resolve_text(args, ctx)
    if not text:
        return ToolResult(text="There is no content to analyze.", data={"final": True})

    payload = ctx.llm.complete_json(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Text:\n{text}"},
        ]
    )

    label = as_str(payload.get("label")).lower() or "neutral"
    if label not in VALID:
        label = "neutral"
    try:
        confidence = float(payload.get("confidence"))
    except (TypeError, ValueError):
        confidence = 0.5
    confidence = round(min(1.0, max(0.0, confidence)), 2)
    justification = as_str(payload.get("justification"), "No justification provided.")

    formatted = f"Sentiment: {label} (confidence {confidence})\nJustification: {justification}"
    return ToolResult(
        text=formatted,
        data={"final": True, "label": label, "confidence": confidence},
    )


TOOL = Tool(name=NAME, description=DESCRIPTION, parameters=PARAMETERS, handler=run)
