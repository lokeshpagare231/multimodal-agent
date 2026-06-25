from app.agent.orchestrator import Orchestrator
from app.agent.tools import fetch_youtube
from tests.conftest import make_bundle, make_input

YT = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def _tools_called(response):
    return [s.tool for s in response.trace if s.type == "tool_call"]


def test_case_1_audio_transcription_and_summary(fake_llm, settings):
    bundle = make_bundle(
        [
            make_input(
                "audio",
                "A lecture about neural networks and training.",
                metadata={"duration_sec": 312},
            )
        ]
    )
    response = Orchestrator(fake_llm, settings).run("", bundle)
    assert response.status == "completed"
    bullets = [line for line in response.answer.splitlines() if line.startswith("- ")]
    assert len(bullets) == 3
    assert response.extracted.inputs[0].metadata["duration_sec"] == 312


def test_case_2_pdf_action_items_only(fake_llm, settings):
    bundle = make_bundle(
        [
            make_input(
                "pdf",
                "Notes... Action Items: finalize roadmap; migrate cache.",
                filename="notes.pdf",
            )
        ]
    )
    response = Orchestrator(fake_llm, settings).run("What are the action items?", bundle)
    assert response.status == "completed"
    assert "conversational_answer" in _tools_called(response)
    assert "action item" in response.answer.lower()


def test_case_3_image_code_explain(fake_llm, settings):
    code = "def find_duplicates(items):\n    ..."
    bundle = make_bundle([make_input("image", code, filename="code.png")])
    response = Orchestrator(fake_llm, settings).run("Explain", bundle)
    assert response.status == "completed"
    assert "explain_code" in _tools_called(response)
    assert "O(" in response.answer
    assert "bug" in response.answer.lower()


def test_case_4_cross_input_youtube_chain(monkeypatch, fake_llm, settings):
    monkeypatch.setattr(
        fetch_youtube, "_fetch", lambda vid, s: "Transcript: attention mechanisms explained."
    )
    bundle = make_bundle(
        [make_input("pdf", f"Primary source: {YT}", urls=[YT], filename="brief.pdf")]
    )
    response = Orchestrator(fake_llm, settings).run(
        "Hit the YT URL in this PDF and give me a summary of it", bundle
    )
    called = _tools_called(response)
    assert called == ["fetch_youtube_transcript", "summarize"]
    assert response.status == "completed"
    bullets = [line for line in response.answer.splitlines() if line.startswith("- ")]
    assert len(bullets) == 3


def test_case_4_youtube_failure_is_graceful(monkeypatch, fake_llm, settings):
    def boom(vid, s):
        raise RuntimeError("ip blocked")

    monkeypatch.setattr(fetch_youtube, "_fetch", boom)
    bundle = make_bundle(
        [make_input("pdf", f"Primary source: {YT}", urls=[YT], filename="brief.pdf")]
    )
    response = Orchestrator(fake_llm, settings).run("summarize the linked video", bundle)
    assert response.status == "completed"
    assert "Could not fetch" in response.answer


def test_case_5_multifile_same_topic(fake_llm, settings):
    bundle = make_bundle(
        [
            make_input("audio", "We discuss the v2 roadmap and onboarding.", source_id="input_1"),
            make_input(
                "pdf", "Action items about the v2 roadmap and onboarding.", source_id="input_2"
            ),
        ]
    )
    response = Orchestrator(fake_llm, settings).run(
        "Do the audio and the document discuss the same topic?", bundle
    )
    assert response.status == "completed"
    assert "compare_inputs" in _tools_called(response)
    assert "Verdict:" in response.answer
