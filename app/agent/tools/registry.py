from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings
from app.llm.base import LLMClient
from app.schemas import ExtractionBundle


@dataclass
class ToolContext:
    llm: LLMClient
    settings: Settings
    bundle: ExtractionBundle
    query: str = ""
    scratch: dict[str, Any] = field(default_factory=dict)

    def get_input(self, source_id: str):
        for inp in self.bundle.inputs:
            if inp.source_id == source_id:
                return inp
        return None

    def combined_text(self, limit: int | None = None) -> str:
        blocks = []
        for inp in self.bundle.inputs:
            if not inp.text:
                continue
            label = f"[{inp.source_id} | {inp.kind}{' ' + inp.filename if inp.filename else ''}]"
            blocks.append(f"{label}\n{inp.text}")
        joined = "\n\n".join(blocks)
        if limit and len(joined) > limit:
            joined = joined[:limit]
        return joined


@dataclass
class ToolResult:
    text: str
    data: dict[str, Any] = field(default_factory=dict)


Handler = Callable[[dict, ToolContext], ToolResult]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler

    def spec(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    def __init__(self, tools: list[Tool]):
        self._tools = {t.name: t for t in tools}

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self._tools.values()]

    def describe(self) -> str:
        lines = []
        for t in self._tools.values():
            params = ", ".join(t.parameters.get("properties", {}).keys()) or "none"
            lines.append(f"- {t.name}({params}): {t.description}")
        return "\n".join(lines)


def build_registry() -> ToolRegistry:
    from app.agent.tools import (
        answer,
        compare_inputs,
        explain_code,
        extract,
        fetch_url,
        fetch_youtube,
        sentiment,
        summarize,
    )

    return ToolRegistry(
        [
            extract.TOOL,
            fetch_youtube.TOOL,
            fetch_url.TOOL,
            answer.TOOL,
            summarize.TOOL,
            sentiment.TOOL,
            explain_code.TOOL,
            compare_inputs.TOOL,
        ]
    )
