from app.agent.orchestrator import Orchestrator
from app.agent.planner import heuristic_plan, plan
from app.agent.tools.registry import build_registry
from tests.conftest import make_bundle, make_input


def test_bare_text_triggers_clarification():
    bundle = make_bundle([make_input("text", "I really love this new phone.")])
    result = heuristic_plan("", bundle)
    assert result.needs_clarification is True
    assert result.clarification_question


def test_clear_query_does_not_clarify():
    bundle = make_bundle([make_input("pdf", "Action items: ship v2.")])
    result = heuristic_plan("what are the action items?", bundle)
    assert result.needs_clarification is False
    assert result.plan


def test_audio_only_summarizes():
    bundle = make_bundle([make_input("audio", "a spoken lecture", metadata={"duration_sec": 120})])
    result = heuristic_plan("", bundle)
    assert [s.tool for s in result.plan] == ["summarize"]


def test_youtube_chain_planned():
    bundle = make_bundle(
        [
            make_input(
                "pdf", "link https://youtu.be/dQw4w9WgXcQ", urls=["https://youtu.be/dQw4w9WgXcQ"]
            )
        ]
    )
    result = heuristic_plan("hit the yt url in this pdf and summarize it", bundle)
    assert [s.tool for s in result.plan] == ["fetch_youtube_transcript", "summarize"]


def test_planner_consumes_llm_json(fake_llm, settings):
    fake_llm.plan_payload = {
        "goal_summary": "summarize",
        "constraints": [],
        "needs_clarification": False,
        "clarification_question": None,
        "plan": [{"tool": "summarize", "why": "user asked", "args_hint": {}}],
    }
    bundle = make_bundle([make_input("text", "some content")])
    result = plan(fake_llm, build_registry(), "summarize this", bundle, settings)
    assert [s.tool for s in result.plan] == ["summarize"]


def test_clarification_gate_stops_execution(fake_llm, settings):
    fake_llm.plan_payload = {
        "needs_clarification": True,
        "clarification_question": "Summary or sentiment?",
        "plan": [],
    }
    orch = Orchestrator(fake_llm, settings)
    bundle = make_bundle([make_input("text", "ambiguous content")])
    response = orch.run("", bundle)
    assert response.status == "needs_clarification"
    assert response.clarification_question == "Summary or sentiment?"
    assert not any(s.type == "tool_call" for s in response.trace)
