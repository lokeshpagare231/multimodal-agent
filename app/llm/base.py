from collections.abc import Iterator
from typing import Protocol, runtime_checkable

Message = dict[str, str]


@runtime_checkable
class LLMClient(Protocol):
    def complete(
        self,
        messages: list[Message],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str: ...

    def complete_json(
        self,
        messages: list[Message],
        max_tokens: int | None = None,
    ) -> dict: ...

    def stream(
        self,
        messages: list[Message],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[str]: ...

    def count_tokens(self, text: str) -> int: ...
