from collections.abc import Iterator

import httpx

from app.config import Settings
from app.llm.base import Message
from app.llm.utils import loads_lenient

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class GeminiLLM:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = settings.gemini_model

    def _build_body(self, messages: list[Message], json_mode: bool) -> dict:
        system_parts: list[str] = []
        contents: list[dict] = []
        for message in messages:
            role = message["role"]
            if role == "system":
                system_parts.append(message["content"])
                continue
            gemini_role = "model" if role == "assistant" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": message["content"]}]})

        body: dict = {"contents": contents, "generationConfig": {}}
        if system_parts:
            body["systemInstruction"] = {"parts": [{"text": "\n".join(system_parts)}]}
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        return body

    def _generate(
        self,
        messages: list[Message],
        json_mode: bool,
        max_tokens: int | None,
        temperature: float | None,
    ) -> str:
        body = self._build_body(messages, json_mode)
        if max_tokens:
            body["generationConfig"]["maxOutputTokens"] = max_tokens
        if temperature is not None:
            body["generationConfig"]["temperature"] = temperature

        headers = {
            "x-goog-api-key": self.settings.gemini_api_key or "",
            "Content-Type": "application/json",
        }
        url = f"{BASE_URL}/{self.model}:generateContent"
        with httpx.Client(timeout=self.settings.gemini_timeout) as client:
            response = client.post(url, json=body, headers=headers)
            response.raise_for_status()
            data = response.json()
        return _extract_text(data)

    def complete(
        self,
        messages: list[Message],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        temp = self.settings.llama_temperature if temperature is None else temperature
        return self._generate(
            messages, False, max_tokens or self.settings.llama_max_tokens, temp
        ).strip()

    def complete_json(self, messages: list[Message], max_tokens: int | None = None) -> dict:
        text = self._generate(messages, True, max_tokens or self.settings.llama_max_tokens, 0.1)
        return loads_lenient(text)

    def stream(
        self,
        messages: list[Message],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[str]:
        yield self.complete(messages, max_tokens, temperature)

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)


def _extract_text(data: dict) -> str:
    try:
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(part.get("text", "") for part in parts)
    except (KeyError, IndexError, TypeError):
        return ""
