import pytest

from app.config import Settings
from app.schemas import ExtractedInput, ExtractionBundle


class FakeLLM:
    def __init__(self):
        self.plan_payload = None
        self.summary_payload = {
            "one_liner": "A concise overview of the content.",
            "bullets": ["First key point", "Second key point", "Third key point"],
            "five_sentence": "Sentence one. Sentence two. Sentence three. Sentence four. Sentence five.",
        }
        self.sentiment_payload = {
            "label": "positive",
            "confidence": 0.91,
            "justification": "The text uses upbeat, approving language.",
        }
        self.code_payload = {
            "language": "Python",
            "explanation": "It collects duplicate values from a list.",
            "bugs": ["Uses a nested loop and reports duplicates multiple times."],
            "time_complexity": "O(n^2) because of the nested loop.",
        }
        self.compare_payload = {
            "verdict": "Yes, both discuss product planning.",
            "analysis": "Each input references the v2 roadmap and onboarding.",
        }
        self.answer_text = "The action items are to finalize the roadmap and migrate the cache."
        self.calls = []

    def _tag(self, messages):
        system = next((m["content"] for m in messages if m["role"] == "system"), "").lower()
        if "planner" in system:
            return "plan"
        if "summarizer" in system:
            return "summary"
        if "sentiment classifier" in system:
            return "sentiment"
        if "senior software engineer" in system:
            return "code"
        if "compare multiple documents" in system:
            return "compare"
        return "other"

    def complete_json(self, messages, max_tokens=None):
        tag = self._tag(messages)
        self.calls.append(("json", tag))
        return {
            "plan": self.plan_payload,
            "summary": self.summary_payload,
            "sentiment": self.sentiment_payload,
            "code": self.code_payload,
            "compare": self.compare_payload,
        }.get(tag) or {}

    def complete(self, messages, max_tokens=None, temperature=None):
        self.calls.append(("text", self._tag(messages)))
        return self.answer_text

    def stream(self, messages, max_tokens=None, temperature=None):
        yield self.answer_text

    def count_tokens(self, text):
        return max(1, len(text) // 4)


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def settings():
    return Settings()


def make_input(kind, text, source_id="input_1", filename=None, urls=None, metadata=None):
    return ExtractedInput(
        source_id=source_id,
        kind=kind,
        filename=filename,
        text=text,
        detected_urls=urls or [],
        metadata=metadata or {},
    )


def make_bundle(inputs):
    urls = []
    for i in inputs:
        urls.extend(i.detected_urls)
    return ExtractionBundle(inputs=inputs, all_urls=list(dict.fromkeys(urls)))


@pytest.fixture
def text_pdf_bytes():
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(
        fitz.Rect(56, 56, 540, 760),
        "Action Items\n- Finalize the roadmap by Friday.\n- Migrate the cache this month.",
        fontsize=12,
    )
    data = doc.tobytes()
    doc.close()
    return data
