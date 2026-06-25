from app.agent.tools.registry import Tool, ToolContext, ToolResult
from app.ingestion.url_detect import is_youtube_url

NAME = "fetch_url"
DESCRIPTION = (
    "Download and clean the main text of a non-YouTube web page or article URL found in the "
    "inputs. Use for cross-input reference resolution when the user wants a linked page read."
)
PARAMETERS = {
    "type": "object",
    "properties": {
        "url": {
            "type": "string",
            "description": "Page URL; if omitted the agent uses a detected one",
        },
    },
}


def _resolve_url(args: dict, ctx: ToolContext) -> str | None:
    url = args.get("url")
    if url and not is_youtube_url(url):
        return url
    for candidate in ctx.bundle.all_urls:
        if not is_youtube_url(candidate):
            return candidate
    return None


def run(args: dict, ctx: ToolContext) -> ToolResult:
    import httpx
    import trafilatura

    url = _resolve_url(args, ctx)
    if not url:
        return ToolResult(text="No fetchable URL was found in the inputs.", data={"ok": False})

    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; MultimodalAgent/1.0)"}
        with httpx.Client(timeout=ctx.settings.request_timeout, follow_redirects=True) as client:
            response = client.get(url, headers=headers)
            response.raise_for_status()
            html = response.text

        content = trafilatura.extract(html, include_comments=False, include_tables=False)
        if not content:
            return ToolResult(
                text=f"Fetched {url} but could not extract readable article text.",
                data={"ok": False, "url": url},
            )

        content = content.strip()
        ctx.scratch["fetched_content"] = content
        ctx.scratch["fetched_source"] = url
        return ToolResult(text=content, data={"ok": True, "final": False, "url": url})
    except Exception as exc:
        return ToolResult(
            text=f"Could not fetch {url} ({type(exc).__name__}).",
            data={"ok": False, "url": url},
        )


TOOL = Tool(name=NAME, description=DESCRIPTION, parameters=PARAMETERS, handler=run)
