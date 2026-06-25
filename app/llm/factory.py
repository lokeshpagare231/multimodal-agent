from functools import lru_cache

from app.config import Settings, get_settings
from app.llm.base import LLMClient
from app.llm.fallback import FallbackLLM
from app.llm.gemini_client import GeminiLLM
from app.llm.local_client import LocalLLM


def build_llm(settings: Settings) -> LLMClient:
    provider = settings.llm_provider.lower()

    if provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        return GeminiLLM(settings)

    if provider == "local":
        local = LocalLLM(settings)
        if settings.gemini_api_key:
            return FallbackLLM(local, GeminiLLM(settings))
        return local

    raise ValueError(f"unsupported llm provider: {settings.llm_provider}")


@lru_cache
def get_llm() -> LLMClient:
    return build_llm(get_settings())
