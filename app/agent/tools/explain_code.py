from app.agent.tools._shared import as_str, resolve_text
from app.agent.tools.registry import Tool, ToolContext, ToolResult

NAME = "explain_code"
DESCRIPTION = (
    "Explain a code snippet: detect the language, describe what the code does, flag any bugs, and "
    "state its time complexity. Handles imperfect OCR text from code screenshots."
)
PARAMETERS = {
    "type": "object",
    "properties": {
        "code": {"type": "string"},
        "source_id": {"type": "string"},
    },
}

SYSTEM = (
    "You are a senior software engineer reviewing a code snippet that may come from imperfect OCR. "
    "Respond with a JSON object containing: "
    '"language" (the detected programming language), '
    '"explanation" (what the code does, in plain English), '
    '"bugs" (an array of strings describing bugs or risks, empty if none), and '
    '"time_complexity" (Big-O notation with a short reason).'
)


def _resolve_code(args: dict, ctx: ToolContext) -> str:
    code = (args.get("code") or "").strip()
    if code:
        return code
    return resolve_text(args, ctx)


def run(args: dict, ctx: ToolContext) -> ToolResult:
    code = _resolve_code(args, ctx)
    if not code:
        return ToolResult(text="There is no code to explain.", data={"final": True})

    payload = ctx.llm.complete_json(
        [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Code:\n{code}"},
        ]
    )

    language = as_str(payload.get("language"), "unknown")
    explanation = as_str(payload.get("explanation"), "No explanation produced.")
    bugs = payload.get("bugs") or []
    if not isinstance(bugs, list):
        bugs = [as_str(bugs)]
    bugs = [as_str(b) for b in bugs if as_str(b)]
    complexity = as_str(payload.get("time_complexity"), "Not determined.")

    bug_block = "\n".join(f"- {b}" for b in bugs) if bugs else "- No obvious bugs detected."
    formatted = (
        f"Language: {language}\n\n"
        f"What it does:\n{explanation}\n\n"
        f"Potential bugs:\n{bug_block}\n\n"
        f"Time complexity: {complexity}"
    )
    return ToolResult(
        text=formatted,
        data={"final": True, "language": language, "bugs": bugs},
    )


TOOL = Tool(name=NAME, description=DESCRIPTION, parameters=PARAMETERS, handler=run)
