from app.agent.tools.registry import ToolRegistry
from app.config import Settings
from app.ingestion.url_detect import is_youtube_url
from app.llm.base import LLMClient
from app.schemas import ExtractionBundle, Plan, PlanStep

SYSTEM = """You are the planner of a multimodal agent. The inputs have already been extracted to text.
Decide the minimum sequence of tools to satisfy the user's goal, or ask one clarifying question.

Available tools:
{tools}

Rules:
- Output a single JSON object only.
- Use the fewest tools needed. Do not add redundant steps.
- If a YouTube link was detected and the user wants its content, use fetch_youtube_transcript then summarize.
- If two or more inputs must be compared, use compare_inputs.
- Set needs_clarification to true ONLY when the goal is genuinely ambiguous (for example bare text or a
  document with no instruction and several equally plausible tasks). A clear instruction means you must act.
- A lone audio file with no instruction means: summarize it (transcription already happened).

JSON shape:
{{"goal_summary": str, "constraints": [str], "needs_clarification": bool,
 "clarification_question": str or null,
 "plan": [{{"tool": str, "why": str, "args_hint": {{}}}}]}}

Examples:
Inputs: text only. Query: "" -> {{"goal_summary":"unclear","constraints":[],"needs_clarification":true,"clarification_question":"Could you clarify whether you want a summary or sentiment analysis?","plan":[]}}
Inputs: pdf. Query: "What are the action items?" -> {{"goal_summary":"list action items","constraints":["only action items"],"needs_clarification":false,"clarification_question":null,"plan":[{{"tool":"conversational_answer","why":"answer the question from the document","args_hint":{{}}}}]}}
Inputs: image. Query: "Explain" -> {{"goal_summary":"explain code in image","constraints":[],"needs_clarification":false,"clarification_question":null,"plan":[{{"tool":"explain_code","why":"image holds a code snippet","args_hint":{{}}}}]}}
Inputs: pdf with youtube url. Query: "Hit the YT URL in this PDF and summarize it" -> {{"goal_summary":"summarize linked video","constraints":[],"needs_clarification":false,"clarification_question":null,"plan":[{{"tool":"fetch_youtube_transcript","why":"PDF contains a YouTube link","args_hint":{{}}}},{{"tool":"summarize","why":"produce the three-format summary","args_hint":{{}}}}]}}
Inputs: audio and pdf. Query: "Do they discuss the same topic?" -> {{"goal_summary":"compare topics","constraints":[],"needs_clarification":false,"clarification_question":null,"plan":[{{"tool":"compare_inputs","why":"compare the two inputs","args_hint":{{"aspect":"topic"}}}}]}}
"""


def build_bundle_view(bundle: ExtractionBundle) -> str:
    if not bundle.inputs:
        return "(no files uploaded)"
    lines = []
    for inp in bundle.inputs:
        conf = f"{round(inp.confidence * 100)}%" if inp.confidence is not None else "n/a"
        preview = inp.text[:350].replace("\n", " ")
        urls = f" urls={inp.detected_urls}" if inp.detected_urls else ""
        lines.append(f"{inp.source_id} kind={inp.kind} conf={conf}{urls}\n  text: {preview}")
    return "\n".join(lines)


def plan(
    llm: LLMClient,
    registry: ToolRegistry,
    query: str,
    bundle: ExtractionBundle,
    settings: Settings,
) -> Plan:
    system = SYSTEM.format(tools=registry.describe())
    user = f"Inputs:\n{build_bundle_view(bundle)}\n\nQuery: {query or '(none)'}"

    try:
        payload = llm.complete_json(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=400,
        )
        parsed = _coerce(payload, registry)
        if parsed is not None:
            return parsed
    except Exception:
        pass

    return heuristic_plan(query, bundle)


def _coerce(payload: dict, registry: ToolRegistry) -> Plan | None:
    if not isinstance(payload, dict):
        return None
    valid = set(registry.names())
    raw_steps = payload.get("plan") or []
    steps = []
    for item in raw_steps:
        if isinstance(item, dict) and item.get("tool") in valid:
            steps.append(
                PlanStep(
                    tool=item["tool"],
                    why=str(item.get("why", "")),
                    args_hint=item.get("args_hint") or {},
                )
            )

    needs = bool(payload.get("needs_clarification"))
    question = payload.get("clarification_question")
    if needs and not question:
        question = "Could you clarify what you would like me to do with these inputs?"
    if not needs and not steps:
        return None

    return Plan(
        goal_summary=str(payload.get("goal_summary", "")),
        constraints=[str(c) for c in (payload.get("constraints") or [])],
        needs_clarification=needs,
        clarification_question=question if needs else None,
        plan=steps,
    )


def heuristic_plan(query: str, bundle: ExtractionBundle) -> Plan:
    q = (query or "").lower().strip()
    kinds = {i.kind for i in bundle.inputs if i.text or i.kind == "audio"}
    has_youtube = any(is_youtube_url(u) for u in bundle.all_urls)
    multi = len([i for i in bundle.inputs if i.text]) >= 2

    def step(tool, why, **hint):
        return PlanStep(tool=tool, why=why, args_hint=hint)

    if not q and not bundle.inputs:
        return Plan(
            needs_clarification=True,
            clarification_question="What would you like me to help you with?",
        )

    if not q and kinds == {"text"}:
        return Plan(
            needs_clarification=True,
            clarification_question="Could you clarify whether you want a summary or sentiment analysis?",
        )
    if not q and kinds == {"pdf"}:
        return Plan(
            needs_clarification=True,
            clarification_question="What would you like me to do with this document?",
        )

    wants_summary = any(k in q for k in ["summar", "tl;dr", "overview", "recap"])
    wants_sentiment = any(k in q for k in ["sentiment", "tone", "feel", "positive or negative"])
    wants_compare = any(k in q for k in ["same topic", "compare", "difference", "related", "both"])
    wants_code = any(k in q for k in ["explain", "code", "bug", "complexity", "function"])
    wants_transcript = any(k in q for k in ["transcript", "youtube", "yt", "video", "url", "link"])

    if has_youtube and (wants_transcript or wants_summary or not q):
        return Plan(
            goal_summary="summarize linked video",
            plan=[
                step("fetch_youtube_transcript", "a YouTube link was detected in the inputs"),
                step("summarize", "summarize the fetched transcript"),
            ],
        )
    if multi and wants_compare:
        return Plan(
            goal_summary="compare inputs",
            plan=[step("compare_inputs", "more than one input must be compared", aspect="topic")],
        )
    if wants_code or ("image" in kinds and not q):
        return Plan(
            goal_summary="explain code", plan=[step("explain_code", "code snippet detected")]
        )
    if wants_sentiment:
        return Plan(
            goal_summary="sentiment", plan=[step("analyze_sentiment", "user asked for sentiment")]
        )
    if wants_summary or (not q and kinds == {"audio"}):
        return Plan(goal_summary="summarize", plan=[step("summarize", "summarization requested")])

    return Plan(
        goal_summary="answer the question",
        plan=[step("conversational_answer", "general question grounded in the inputs")],
    )
