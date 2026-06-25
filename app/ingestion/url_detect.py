import re

URL_PATTERN = re.compile(r"https?://[^\s<>\"'\]\)]+", re.IGNORECASE)

YOUTUBE_PATTERN = re.compile(
    r"(?:youtube\.com/(?:watch\?(?:[^\s&]*&)*v=|embed/|shorts/|live/)|youtu\.be/)"
    r"([A-Za-z0-9_-]{11})",
    re.IGNORECASE,
)


def find_urls(text: str) -> list[str]:
    if not text:
        return []
    found = [u.rstrip(".,);]") for u in URL_PATTERN.findall(text)]
    seen: list[str] = []
    for u in found:
        if u not in seen:
            seen.append(u)
    return seen


def is_youtube_url(url: str) -> bool:
    return bool(YOUTUBE_PATTERN.search(url or ""))


def youtube_video_id(url: str) -> str | None:
    match = YOUTUBE_PATTERN.search(url or "")
    return match.group(1) if match else None


def dedupe_urls(urls: list[str]) -> list[str]:
    out: list[str] = []
    for u in urls:
        if u not in out:
            out.append(u)
    return out
