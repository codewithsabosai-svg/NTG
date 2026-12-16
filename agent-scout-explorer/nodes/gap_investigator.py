"""Node 9 - Gap Investigator: bounded ReAct over the existing capabilities, only when evidence gaps remain.

The deterministic pipeline runs first. When the validator reports specific gaps (a missing implementation,
callers, an execution path), this node gives a model the gaps and the tools in tools/gap_investigation_tools.py
and lets it Reason -> Select a tool -> Execute -> Observe -> Adapt (LangChain create_agent). Bounds:
ToolCallLimitMiddleware (max_investigation_tool_calls per round), ModelCallLimitMiddleware, and repeated
calls - also from earlier rounds - are not executed again.

The model's final answer may only cite observation ids. Evidence is built in Python from the files at the
observed locations and goes back to the evidence validator; gaps without verified evidence stay
"not established".
"""
from __future__ import annotations

import hashlib
import re
from typing import Literal

from pydantic import BaseModel

import prompts
from llm import LLMUnavailable, chat_model, structured
from nodes.common import NodeRun, excerpt
from state import EvidenceItem, InvestigationResult, ScoutState
from tools.gap_investigation_tools import GapTools, Observation

MAX_EVIDENCE_LINES = 150  # whole bodies of the functions the gaps asked for


class GapOutcome(BaseModel):
    gap_id: str
    status: Literal["established", "unresolved", "not_needed"]
    observation_ids: list[str]
    explanation: str


class InvestigationOutcome(BaseModel):
    outcomes: list[GapOutcome]


def open_gaps(state: ScoutState) -> list:
    """Gaps the validator still reports that no earlier round already gave up on or judged unneeded."""
    val, inv = state.get("validated"), state.get("investigation")
    closed = set(inv.unresolved) if inv else set()
    return [g for g in (val.gaps if val else []) if g.id not in closed]


def _evidence(obs, gap, explanation: str, root: str) -> EvidenceItem:
    kind = {"definition": "definition", "reference": "reference", "relationship": "relationship"}.get(obs.kind, "code")
    end = obs.end_line if kind != "relationship" else obs.start_line
    return EvidenceItem(
        id="I" + hashlib.sha1(f"{kind}|{obs.path}|{obs.start_line}|{obs.symbol}".encode()).hexdigest()[:8],
        kind=kind, claim=obs.claim, path=obs.path, start_line=obs.start_line,
        end_line=min(end, obs.start_line + MAX_EVIDENCE_LINES - 1), symbol=obs.symbol,
        snippet=excerpt(root, obs.path, obs.start_line, end, MAX_EVIDENCE_LINES),
        sources=obs.sources, score=1.2)  # answers a named gap: ranks above general retrieval


def _conclude(run: NodeRun, task, gap_lines: str, observed: dict[str, dict]):
    """The agent stopped without a final answer (budget spent or an error): conclude from the observations."""
    obs = "\n".join(f"{oid}: {o['kind']} {o['path']}:{o['start_line']}-{o['end_line']} {o['symbol'] or ''} - {o['claim']}"
                    for oid, o in observed.items())
    try:
        return structured(InvestigationOutcome, prompts.GAP_CONCLUDE_SYSTEM,
                          prompts.GAP_CONCLUDE_USER.format(request=task.request, gaps=gap_lines, observations=obs))
    except Exception as e:  # noqa: BLE001
        run.warn(f"could not conclude the investigation: {type(e).__name__}: {str(e)[:200]}")
        return None


def gap_investigator(state: ScoutState) -> dict:
    run = NodeRun("gap_investigator")
    root, task, cfg = state["root"], state["task"], state["config"]
    prev = state.get("investigation") or InvestigationResult()
    gaps = open_gaps(state)
    inv = prev.model_copy(deep=True)
    if not gaps:
        return run.update("no open gaps", investigation=inv)

    struct, know = state.get("structural"), state.get("knowledge")
    tools = GapTools(root=root, known_definitions=struct.definitions if struct else [],
                     memory_project=know.memory_project if know else None,
                     done_calls={c: "see earlier round" for c in prev.calls}, first_observation=prev.observations)
    gap_lines = "\n".join(f"{g.id} | {g.kind} | {g.symbol} | {g.reason} | {g.hint_path or '-'}" for g in gaps)
    known = "\n".join(f"{i.id}: {i.kind} {i.path}:{i.start_line}-{i.end_line} {i.symbol or ''}"
                      for i in (state["validated"].items[:15] if state.get("validated") else []))
    previous = ("\nEarlier investigation calls (already done, do not repeat):\n" + "\n".join(prev.steps[-12:])
                if prev.steps else "")
    try:
        from langchain.agents import create_agent
        from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
        from langchain.agents.structured_output import ProviderStrategy
        agent = create_agent(
            chat_model(), tools.as_tools(),
            system_prompt=prompts.GAP_INVESTIGATOR_SYSTEM.format(budget=cfg.max_investigation_tool_calls),
            response_format=ProviderStrategy(InvestigationOutcome),
            middleware=[ToolCallLimitMiddleware(run_limit=cfg.max_investigation_tool_calls, exit_behavior="end"),
                        ModelCallLimitMiddleware(run_limit=cfg.max_investigation_tool_calls + 3, exit_behavior="end")])
        out = agent.invoke({"messages": [("user", prompts.GAP_INVESTIGATOR_USER.format(
            request=task.request, objective=task.objective, gaps=gap_lines, known=known or "-", previous=previous))]},
            {"recursion_limit": 200})  # a safety net only: the limit middlewares bound tool and model calls
        outcome: InvestigationOutcome | None = out.get("structured_response")
    except LLMUnavailable as e:
        run.warn(str(e))
        return run.update("no model: gaps stay not established", investigation=inv)
    except Exception as e:  # noqa: BLE001 - provider failure or recursion limit: conclude from what was observed
        run.warn(f"investigation stopped early: {type(e).__name__}: {str(e)[:200]}")
        outcome = None
    if outcome is None and (tools.observations or prev.observed):
        outcome = _conclude(run, task, gap_lines, {**prev.observed, **{k: vars(v) for k, v in tools.observations.items()}})
    run.used.append("gap_investigation")

    inv.steps += tools.steps
    inv.calls += [k for k in tools.done_calls if k not in prev.calls]
    inv.tool_calls += tools.executed
    inv.observations = prev.observations + len(tools.observations)
    inv.observed |= {oid: vars(o) for oid, o in tools.observations.items()}
    observed = {oid: Observation(**o) for oid, o in inv.observed.items()}  # citable: this and earlier rounds
    by_gap = {o.gap_id: o for o in (outcome.outcomes if outcome else [])}
    added = 0
    reached = " ".join(tools.done_calls)  # this round's calls (with earlier ones): which gaps were looked into
    for g in gaps:
        o = by_gap.get(g.id)
        if (o is None or o.status == "unresolved") and not re.search(rf"\b{re.escape(g.symbol)}\b", reached):
            continue  # not reached within the budget: stays open for the next round
        if o is None:
            inv.unresolved[g.id] = "the investigator gave no conclusion" if outcome else "investigation did not finish"
            continue
        if o.status != "established":
            inv.unresolved[g.id] = f"{o.status}: {o.explanation}"
            continue
        cited = [observed[i] for i in o.observation_ids if i in observed]
        if not cited:  # cited nothing the tools observed: not evidence
            inv.unresolved[g.id] = f"no observed location supports it ({o.explanation})"
            continue
        items = [_evidence(ob, g, o.explanation, root) for ob in cited]
        known_ids = {i.id for i in inv.items}
        inv.items += [i for i in items if i.id not in known_ids]
        inv.resolved[g.id] = [i.id for i in items]
        added += len(items)
    return run.update(f"{len(gaps)} gaps, {tools.executed} tool calls, {added} evidence items; "
                      f"established {sorted(inv.resolved)}; unresolved {sorted(set(inv.unresolved) & {g.id for g in gaps})}",
                      investigation=inv)
