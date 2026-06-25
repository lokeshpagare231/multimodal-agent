import os

import pytest

pytestmark = pytest.mark.live

RUN = os.getenv("RUN_LIVE") == "1"


@pytest.mark.skipif(not RUN, reason="set RUN_LIVE=1 to run live model tests")
def test_live_sentiment_end_to_end():
    from app.agent.orchestrator import Orchestrator
    from app.config import get_settings
    from app.llm.factory import build_llm
    from app.schemas import ExtractedInput, ExtractionBundle

    settings = get_settings()
    orchestrator = Orchestrator(build_llm(settings), settings)
    bundle = ExtractionBundle(
        inputs=[
            ExtractedInput(
                source_id="input_1",
                kind="text",
                text="I absolutely love this product, it works perfectly and made my week.",
            )
        ],
        all_urls=[],
    )
    response = orchestrator.run("what is the sentiment of this?", bundle)
    assert response.status == "completed"
    assert response.answer
    assert any(s.type in {"tool_call", "synthesize"} for s in response.trace)


@pytest.mark.skipif(not RUN, reason="set RUN_LIVE=1 to run live model tests")
def test_live_summary_three_formats():
    from app.agent.tools.registry import ToolContext
    from app.agent.tools.summarize import run
    from app.config import get_settings
    from app.llm.factory import build_llm
    from app.schemas import ExtractedInput, ExtractionBundle

    settings = get_settings()
    text = (
        "Photosynthesis is the process by which green plants convert sunlight into chemical "
        "energy. Chlorophyll in the leaves absorbs light, which drives the conversion of carbon "
        "dioxide and water into glucose and oxygen. The glucose fuels the plant and the oxygen is "
        "released into the air."
    )
    ctx = ToolContext(
        llm=build_llm(settings),
        settings=settings,
        bundle=ExtractionBundle(
            inputs=[ExtractedInput(source_id="input_1", kind="text", text=text)], all_urls=[]
        ),
    )
    result = run({}, ctx)
    bullets = [line for line in result.text.splitlines() if line.startswith("- ")]
    assert len(bullets) == 3
