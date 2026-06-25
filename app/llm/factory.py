from functools import lru_cache

from app.config import Settings, get_settings
from app.llm.base import LLMClient
from app.llm.local_client import LocalLLM


def build_llm(settings: Settings) -> LLMClient:
    provider = settings.llm_provider.lower()
    if provider == "local":
        return LocalLLM(settings)
    raise ValueError(f"unsupported llm provider: {settings.llm_provider}")


@lru_cache
def get_llm() -> LLMClient:
    return build_llm(get_settings())
