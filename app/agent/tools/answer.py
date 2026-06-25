from app.agent.tools._shared import resolve_text
from app.agent.tools.registry import Tool, ToolContext, ToolResult

NAME = "conversational_answer"
DESCRIPTION = (
    "Answer a general or natural-language question in a friendly, helpful way, grounded in the "
    "extracted input content. Use for questions like 'what are the action items?' or open Q&A."
)
PARAMETERS = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "source_id": {"type": "string"},
    },
}

SYSTEM = (
    "You are a helpful assistant. Answer the user's question using only the provided content when "
    "it is relevant. Be concise and direct. If the user asks for specific items (such as action "
    "items), return only those. If the content does not contain the answer, say so plainly."
)


def run(args: dict, ctx: ToolContext) -> ToolResult:
    question = (args.get("question") or ctx.query or "").strip()
    content = resolve_text(args, ctx, prefer_fetched=True)

    user = question if question else "Please respond helpfully to the provided content."
    if content:
        user = f"Question: {user}\n\nContent:\n{content}"

    reply = ctx.llm.complete(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]
    )
    return ToolResult(text=reply.strip(), data={"final": True})


TOOL = Tool(name=NAME, description=DESCRIPTION, parameters=PARAMETERS, handler=run)
