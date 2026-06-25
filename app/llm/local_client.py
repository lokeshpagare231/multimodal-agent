import os
import threading
from collections.abc import Iterator

from app.config import Settings
from app.llm.base import Message


class LocalLLM:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()

    def _ensure_loaded(self):
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            from llama_cpp import Llama

            common = dict(
                n_ctx=self.settings.llama_n_ctx,
                n_gpu_layers=self.settings.llama_n_gpu_layers,
                n_threads=self.settings.llama_threads,
                chat_format="llama-2",
                verbose=False,
            )
            if os.path.exists(self.settings.model_path):
                self._model = Llama(model_path=self.settings.model_path, **common)
            else:
                self._model = Llama.from_pretrained(
                    repo_id=self.settings.model_hf_repo,
                    filename=self.settings.model_hf_file,
                    **common,
                )

    def complete(
        self,
        messages: list[Message],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        self._ensure_loaded()
        with self._lock:
            result = self._model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens or self.settings.llama_max_tokens,
                temperature=self.settings.llama_temperature if temperature is None else temperature,
            )
        return result["choices"][0]["message"]["content"].strip()

    def complete_json(self, messages: list[Message], max_tokens: int | None = None) -> dict:
        self._ensure_loaded()
        with self._lock:
            result = self._model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens or self.settings.llama_max_tokens,
                temperature=0.1,
                response_format={"type": "json_object"},
            )
        raw = result["choices"][0]["message"]["content"]
        return _loads_lenient(raw)

    def stream(
        self,
        messages: list[Message],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[str]:
        self._ensure_loaded()
        with self._lock:
            for chunk in self._model.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens or self.settings.llama_max_tokens,
                temperature=self.settings.llama_temperature if temperature is None else temperature,
                stream=True,
            ):
                delta = chunk["choices"][0].get("delta", {})
                piece = delta.get("content")
                if piece:
                    yield piece

    def count_tokens(self, text: str) -> int:
        if self._model is not None:
            try:
                return len(self._model.tokenize(text.encode("utf-8", "ignore")))
            except Exception:
                pass
        return max(1, len(text) // 4)


def _loads_lenient(raw: str) -> dict:
    import json

    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    try:
        return json.loads(raw)
    except Exception:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(raw[start : end + 1])
            except Exception:
                pass
    return {}
