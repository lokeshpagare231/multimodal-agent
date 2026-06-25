from app.agent.tools.registry import Tool, ToolContext, ToolResult

NAME = "extract_text"
DESCRIPTION = (
    "Return the already extracted/transcribed text and OCR/STT confidence for the inputs. "
    "Use when the user just wants the raw extracted content of an image, PDF or audio file."
)
PARAMETERS = {
    "type": "object",
    "properties": {
        "source_id": {"type": "string", "description": "Optional input id like input_1"},
    },
}


def run(args: dict, ctx: ToolContext) -> ToolResult:
    source_id = args.get("source_id")
    targets = []
    if source_id:
        inp = ctx.get_input(source_id)
        if inp:
            targets = [inp]
    if not targets:
        targets = [i for i in ctx.bundle.inputs if i.text]

    if not targets:
        return ToolResult(text="No extractable text was found in the provided inputs.")

    blocks = []
    for inp in targets:
        header = f"{inp.kind}" + (f" ({inp.filename})" if inp.filename else "")
        conf = f" — confidence {round(inp.confidence * 100)}%" if inp.confidence is not None else ""
        meta = ""
        if inp.metadata.get("duration_sec"):
            meta = f" — duration {inp.metadata['duration_sec']}s"
        elif inp.metadata.get("pages"):
            meta = f" — {inp.metadata['pages']} page(s)"
        blocks.append(f"{header}{conf}{meta}:\n{inp.text}")

    text = "\n\n".join(blocks)
    return ToolResult(text=text, data={"final": False})


TOOL = Tool(name=NAME, description=DESCRIPTION, parameters=PARAMETERS, handler=run)
