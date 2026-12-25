"""LangGraph persona turn: plan -> retrieve -> generate -> check, with one rewrite at most."""

from __future__ import annotations

from app.core.config import get_settings
from app.prompts.persona_chat import persona_turn_prompt
from app.prompts.validation import fact_check_prompt
from app.services import evidence as evidence_service
from app.services import gemini as gemini_service
from app.services.evidence import Evidence, QueryPlan
from app.services.guardrails import Answerability, find_issues, unknown_reply
from app.services.history_router import is_small_talk
from collections.abc import Callable
from functools import lru_cache
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
import logging
from pydantic import BaseModel, Field
import time
from typing import Any, Literal, TypedDict

logger = logging.getLogger("chatmemory.persona_chat_graph")

Stage = Literal["plan", "retrieve", "generate", "check"]
StageSink = Callable[[dict[str, Any]], None]


class PersonaAnswer(BaseModel):
    """Field order matters: the model commits to its evidence before it writes."""

    answerability: Answerability
    evidence_ids: list[str] = Field(default_factory=list)
    messages: list[str]

    @property
    def text(self) -> str:
        return " ".join(self.messages)


class FactCheck(BaseModel):
    unsupported_claims: list[str]


class PersonaInput(TypedDict):
    workspace_id: str
    person_name: str
    system: str
    background: str
    own_messages: list[str]
    members: list[str]
    message: str
    history: list[dict[str, str]]
    summary: str


class PersonaState(PersonaInput):
    """Inputs plus what the nodes fill in, in pipeline order."""

    plan: QueryPlan
    evidence: list[Evidence]
    answer: PersonaAnswer
    issues: list[str]
    attempts: int


class PersonaTurn(BaseModel):
    """The finished turn, with every field present."""

    plan: QueryPlan
    evidence: list[Evidence]
    answer: PersonaAnswer
    attempts: int


def _stage(config: RunnableConfig, stage: Stage, output: dict[str, Any] | None = None) -> None:
    sink: StageSink | None = (config.get("configurable") or {}).get("on_stage")
    if sink:
        status = "running" if output is None else "done"
        sink({"type": "stage", "stage": stage, "status": status, "input": None, "output": output})


def _ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _conversation(state: PersonaState) -> str:
    lines = [
        f"{'Them' if t['role'] == 'user' else 'You'}: {t['content']}" for t in state["history"]
    ]
    if state.get("summary"):
        lines.insert(0, f"(Earlier, summarised) {state['summary']}")
    return "\n".join(lines)


def _plan(state: PersonaState, config: RunnableConfig) -> dict[str, Any]:
    started = time.perf_counter()
    _stage(config, "plan")
    if is_small_talk(state["message"]):
        plan = QueryPlan(intent="small_talk", standalone_question=state["message"])
    else:
        plan = evidence_service.plan_query(
            state["workspace_id"], state["message"], state["history"]
        )
    _stage(config, "plan", {**plan.model_dump(exclude_none=True), "ms": _ms(started)})
    return {"plan": plan, "evidence": [], "issues": [], "attempts": 0}


def _after_plan(state: PersonaState) -> str:
    return "generate" if state["plan"].intent == "small_talk" else "retrieve"


def _retrieve(state: PersonaState, config: RunnableConfig) -> dict[str, Any]:
    started = time.perf_counter()
    _stage(config, "retrieve")
    evidence = evidence_service.gather(state["workspace_id"], state["plan"])
    top = max(evidence, key=lambda e: e.score, default=None)
    _stage(
        config,
        "retrieve",
        {
            "evidence": len(evidence),
            "top_score": round(top.score, 2) if top else 0,
            "top_snippet": (top.summary or top.lines[0].text)[:80] if top else None,
            "ms": _ms(started),
        },
    )
    return {"evidence": evidence}


def _generate(state: PersonaState, config: RunnableConfig) -> dict[str, Any]:
    started = time.perf_counter()
    _stage(config, "generate")
    prompt = persona_turn_prompt(
        message=state["message"],
        conversation=_conversation(state),
        evidence="\n\n".join(e.render() for e in state["evidence"]),
        issues=state["issues"],
    )
    answer = gemini_service.generate_structured(
        prompt, PersonaAnswer, system=state["system"], temperature=0.4 if state["issues"] else 0.8
    )
    answer.messages = [m.strip() for m in answer.messages if m.strip()]
    if not answer.messages:
        raise gemini_service.GeminiError("Gemini returned an empty reply")
    _stage(
        config,
        "generate",
        {
            "answerability": answer.answerability,
            "evidence_ids": answer.evidence_ids,
            "attempt": state["attempts"] + 1,
            "ms": _ms(started),
        },
    )
    return {"answer": answer, "attempts": state["attempts"] + 1}


def _check(state: PersonaState, config: RunnableConfig) -> dict[str, Any]:
    answer = state["answer"]
    answerability = answer.answerability
    if answerability == "not_factual":
        if state["plan"].intent in ("small_talk", "opinion"):
            return {"issues": []}
        answerability = "none"  # a factual question cannot skip the checks by relabelling
    started = time.perf_counter()
    _stage(config, "check")
    conversation = f"{_conversation(state)}\nThem: {state['message']}"
    issues = find_issues(
        answer.text,
        answerability=answerability,
        evidence_ids=answer.evidence_ids,
        evidence=state["evidence"],
        conversation=f"{conversation}\n{state['background']}",
        members=state["members"],
    )
    if not issues and get_settings().model_fact_check_enabled:
        try:
            issues = gemini_service.generate_structured(
                fact_check_prompt(
                    answer.text,
                    "\n\n".join(e.render() for e in state["evidence"]),
                    conversation,
                    state["background"],
                ),
                FactCheck,
                temperature=0.0,
                fast=True,
            ).unsupported_claims
        except gemini_service.GeminiError as exc:
            # The deterministic checks already passed; do not lose the reply over this.
            logger.warning("Fact check unavailable: %s", exc)
    _stage(config, "check", {"issues": issues, "ms": _ms(started)})
    return {"issues": issues}


def _after_check(state: PersonaState) -> str:
    if not state["issues"]:
        return END
    return "generate" if state["attempts"] < 2 else "decline"


def _decline(state: PersonaState, config: RunnableConfig) -> dict[str, Any]:
    """Two drafts failed the checks: say so plainly in the person's own words."""
    logger.warning("Declining after failed checks: %s", state["issues"])
    text = unknown_reply(state["own_messages"])
    _stage(config, "generate", {"answerability": "none", "declined": True})
    return {"answer": PersonaAnswer(answerability="none", messages=[text])}


@lru_cache(maxsize=1)
def _graph() -> CompiledStateGraph:
    graph = StateGraph(PersonaState, input_schema=PersonaInput)
    graph.add_node("plan", _plan)
    graph.add_node("retrieve", _retrieve)
    graph.add_node("generate", _generate)
    graph.add_node("check", _check)
    graph.add_node("decline", _decline)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", _after_plan, ["retrieve", "generate"])
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "check")
    graph.add_conditional_edges("check", _after_check, ["generate", "decline", END])
    graph.add_edge("decline", END)
    return graph.compile()


def run_persona_turn(state: PersonaInput, on_stage: StageSink | None = None) -> PersonaTurn:
    result = _graph().invoke(state, {"configurable": {"on_stage": on_stage}})
    return PersonaTurn.model_validate(result)
