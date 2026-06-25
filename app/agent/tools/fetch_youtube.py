from app.agent.tools.registry import Tool, ToolContext, ToolResult
from app.config import Settings
from app.ingestion.url_detect import is_youtube_url, youtube_video_id

NAME = "fetch_youtube_transcript"
DESCRIPTION = (
    "Fetch the transcript of a YouTube video given its URL. Use when a YouTube link is found in "
    "any input and the user wants its content. Returns a fallback message if the transcript "
    "cannot be retrieved."
)
PARAMETERS = {
    "type": "object",
    "properties": {
        "url": {
            "type": "string",
            "description": "YouTube URL; if omitted the agent uses a detected one",
        },
    },
}

FALLBACK = (
    "Could not fetch the YouTube transcript — the video may have transcripts disabled, be "
    "unavailable, or YouTube is blocking this server's IP. Set WEBSHARE_PROXY_USERNAME and "
    "WEBSHARE_PROXY_PASSWORD (or PROXY_URL) to enable transcript fetching from a hosted server."
)


def _proxy_config(settings: Settings):
    try:
        from youtube_transcript_api.proxies import GenericProxyConfig, WebshareProxyConfig
    except Exception:
        return None
    if settings.webshare_proxy_username and settings.webshare_proxy_password:
        return WebshareProxyConfig(
            proxy_username=settings.webshare_proxy_username,
            proxy_password=settings.webshare_proxy_password,
        )
    if settings.proxy_url:
        return GenericProxyConfig(http_url=settings.proxy_url, https_url=settings.proxy_url)
    return None


def _fetch(video_id: str, settings: Settings) -> str:
    from youtube_transcript_api import YouTubeTranscriptApi

    try:
        api = YouTubeTranscriptApi(proxy_config=_proxy_config(settings))
        fetched = api.fetch(video_id)
        return " ".join(snippet.text for snippet in fetched).strip()
    except TypeError:
        proxies = None
        if settings.proxy_url:
            proxies = {"http": settings.proxy_url, "https": settings.proxy_url}
        data = YouTubeTranscriptApi.get_transcript(video_id, proxies=proxies)
        return " ".join(item["text"] for item in data).strip()


def _resolve_url(args: dict, ctx: ToolContext) -> str | None:
    url = args.get("url")
    if url and is_youtube_url(url):
        return url
    for candidate in ctx.bundle.all_urls:
        if is_youtube_url(candidate):
            return candidate
    return None


def run(args: dict, ctx: ToolContext) -> ToolResult:
    url = _resolve_url(args, ctx)
    if not url:
        return ToolResult(
            text="No YouTube URL was found in the inputs.",
            data={"ok": False, "final": False},
        )

    video_id = youtube_video_id(url)
    if not video_id:
        return ToolResult(text=FALLBACK, data={"ok": False, "final": False, "url": url})

    try:
        transcript = _fetch(video_id, ctx.settings)
        if not transcript:
            return ToolResult(text=FALLBACK, data={"ok": False, "final": False, "url": url})
        ctx.scratch["fetched_content"] = transcript
        ctx.scratch["fetched_source"] = url
        return ToolResult(
            text=transcript,
            data={"ok": True, "final": False, "url": url, "video_id": video_id},
        )
    except Exception as exc:
        return ToolResult(
            text=f"{FALLBACK}\n(technical detail: {type(exc).__name__})",
            data={"ok": False, "final": False, "url": url},
        )


TOOL = Tool(name=NAME, description=DESCRIPTION, parameters=PARAMETERS, handler=run)
