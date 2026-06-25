from app.agent.tools import fetch_youtube
from app.agent.tools.registry import ToolContext, build_registry
from tests.conftest import make_bundle, make_input


def _ctx(fake_llm, settings, inputs, query=""):
    return ToolContext(llm=fake_llm, settings=settings, bundle=make_bundle(inputs), query=query)


def test_all_tool_schemas_valid():
    registry = build_registry()
    for spec in registry.specs():
        assert spec["name"]
        assert spec["description"]
        assert spec["parameters"]["type"] == "object"
        assert "properties" in spec["parameters"]


def test_summarize_three_formats(fake_llm, settings):
    from app.agent.tools.summarize import run

    ctx = _ctx(fake_llm, settings, [make_input("text", "long content to summarize")])
    result = run({}, ctx)
    bullets = [line for line in result.text.splitlines() if line.startswith("- ")]
    assert len(bullets) == 3
    assert result.text.splitlines()[0]


def test_sentiment_has_label_and_confidence(fake_llm, settings):
    from app.agent.tools.sentiment import run

    ctx = _ctx(fake_llm, settings, [make_input("text", "I love it")])
    result = run({}, ctx)
    assert "Sentiment:" in result.text
    assert 0.0 <= result.data["confidence"] <= 1.0
    assert "Justification:" in result.text


def test_explain_code_flags_bugs_and_complexity(fake_llm, settings):
    from app.agent.tools.explain_code import run

    ctx = _ctx(fake_llm, settings, [make_input("image", "def f(): pass")])
    result = run({}, ctx)
    assert "Language:" in result.text
    assert "Time complexity:" in result.text
    assert "O(" in result.text


def test_compare_inputs_needs_two(fake_llm, settings):
    from app.agent.tools.compare_inputs import run

    one = _ctx(fake_llm, settings, [make_input("pdf", "only one")])
    assert "two inputs" in run({}, one).text.lower()

    two = _ctx(
        fake_llm,
        settings,
        [
            make_input("audio", "topic a", source_id="input_1"),
            make_input("pdf", "topic a", source_id="input_2"),
        ],
    )
    result = run({"aspect": "topic"}, two)
    assert "Verdict:" in result.text


def test_youtube_fallback_on_failure(monkeypatch, fake_llm, settings):
    from app.agent.tools.fetch_youtube import run

    def boom(video_id, s):
        raise RuntimeError("blocked")

    monkeypatch.setattr(fetch_youtube, "_fetch", boom)
    ctx = _ctx(
        fake_llm,
        settings,
        [make_input("pdf", "x", urls=["https://youtu.be/dQw4w9WgXcQ"])],
    )
    result = run({}, ctx)
    assert result.data["ok"] is False
    assert "Could not fetch" in result.text


def test_youtube_success(monkeypatch, fake_llm, settings):
    from app.agent.tools.fetch_youtube import run

    monkeypatch.setattr(fetch_youtube, "_fetch", lambda vid, s: "the transcript body")
    ctx = _ctx(fake_llm, settings, [make_input("pdf", "x", urls=["https://youtu.be/dQw4w9WgXcQ"])])
    result = run({}, ctx)
    assert result.data["ok"] is True
    assert ctx.scratch["fetched_content"] == "the transcript body"
