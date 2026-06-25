import logging
from collections.abc import Iterator

from app.llm.base import LLMClient, Message

logger = logging.getLogger("llm.fallback")


class FallbackLLM:
    def __init__(self, primary: LLMClient, secondary: LLMClient):
        self.primary = primary
        self.secondary = secondary
        self.primary_failed = False

    @property
    def active(self) -> str:
        return "secondary" if self.primary_failed else "primary"

    def _dispatch(self, method: str, *args, **kwargs):
        if not self.primary_failed:
            try:
                return getattr(self.primary, method)(*args, **kwargs)
            except Exception as exc:
                logger.warning(
                    "primary llm failed on %s (%s); switching to fallback",
                    method,
                    type(exc).__name__,
                )
                self.primary_failed = True
        return getattr(self.secondary, method)(*args, **kwargs)

    def complete(
        self,
        messages: list[Message],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        return self._dispatch("complete", messages, max_tokens, temperature)

    def complete_json(self, messages: list[Message], max_tokens: int | None = None) -> dict:
        return self._dispatch("complete_json", messages, max_tokens)

    def stream(
        self,
        messages: list[Message],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[str]:
        if not self.primary_failed:
            try:
                yield from self.primary.stream(messages, max_tokens, temperature)
                return
            except Exception as exc:
                logger.warning(
                    "primary stream failed (%s); switching to fallback", type(exc).__name__
                )
                self.primary_failed = True
        yield from self.secondary.stream(messages, max_tokens, temperature)

    def count_tokens(self, text: str) -> int:
        target = self.secondary if self.primary_failed else self.primary
        try:
            return target.count_tokens(text)
        except Exception:
            return max(1, len(text) // 4)
