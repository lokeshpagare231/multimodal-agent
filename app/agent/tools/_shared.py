from app.agent.tools.registry import ToolContext

MAX_TEXT_CHARS = 8000


def resolve_text(args: dict, ctx: ToolContext, prefer_fetched: bool = True) -> str:
    explicit = (args.get("text") or "").strip()
    if explicit:
        return explicit[:MAX_TEXT_CHARS]

    source_id = args.get("source_id")
    if source_id:
        inp = ctx.get_input(source_id)
        if inp and inp.text:
            return inp.text[:MAX_TEXT_CHARS]

    if prefer_fetched and ctx.scratch.get("fetched_content"):
        return ctx.scratch["fetched_content"][:MAX_TEXT_CHARS]

    return ctx.combined_text(limit=MAX_TEXT_CHARS)


def as_str(value, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()
