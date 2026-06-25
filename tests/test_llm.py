from app.config import Settings
from app.llm.factory import build_llm
from app.llm.fallback import FallbackLLM
from app.llm.gemini_client import GeminiLLM, _extract_text
from app.llm.local_client import LocalLLM


class _Boom:
    def complete(self, *a, **k):
        raise RuntimeError("load fail")

    def complete_json(self, *a, **k):
        raise RuntimeError("load fail")

    def stream(self, *a, **k):
        raise RuntimeError("load fail")
        yield ""

    def count_tokens(self, text):
        raise RuntimeError("load fail")


class _Ok:
    def complete(self, *a, **k):
        return "secondary-answer"

    def complete_json(self, *a, **k):
        return {"from": "secondary"}

    def stream(self, *a, **k):
        yield "secondary-answer"

    def count_tokens(self, text):
        return 7


def test_fallback_switches_to_secondary_on_failure():
    llm = FallbackLLM(_Boom(), _Ok())
    assert llm.active == "primary"
    assert llm.complete([{"role": "user", "content": "hi"}]) == "secondary-answer"
    assert llm.primary_failed is True
    assert llm.active == "secondary"
    assert llm.complete_json([{"role": "user", "content": "hi"}]) == {"from": "secondary"}


def test_fallback_prefers_primary_when_ok():
    llm = FallbackLLM(_Ok(), _Boom())
    assert llm.complete([{"role": "user", "content": "hi"}]) == "secondary-answer"
    assert llm.primary_failed is False


def test_gemini_build_body_maps_roles_and_json():
    gemini = GeminiLLM(Settings(gemini_api_key="x"))
    body = gemini._build_body(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], True
    )
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"
    assert body["contents"][0]["role"] == "user"
    assert body["generationConfig"]["responseMimeType"] == "application/json"


def test_gemini_extract_text():
    data = {"candidates": [{"content": {"parts": [{"text": "hello"}]}}]}
    assert _extract_text(data) == "hello"
    assert _extract_text({}) == ""


def test_factory_local_only_without_key():
    assert isinstance(build_llm(Settings(gemini_api_key=None, llm_provider="local")), LocalLLM)


def test_factory_wraps_fallback_with_key():
    assert isinstance(build_llm(Settings(gemini_api_key="x", llm_provider="local")), FallbackLLM)


def test_factory_gemini_provider():
    assert isinstance(build_llm(Settings(gemini_api_key="x", llm_provider="gemini")), GeminiLLM)
