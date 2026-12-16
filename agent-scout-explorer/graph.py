"""Scout Explorer Agent: the LangGraph workflow that turns a coding task into an evidence-backed Scout Report.

    task_understanding -> exploration_strategy -> [discovery] -> [structural] -> [knowledge] -> retrieval
        -> retrieval_feedback -> evidence_validator -> validation_feedback -> scout_report
                                            ^                     |
                                            +-- gap_investigator <+  (specific gaps, model available)

Engines in [] run only when the ExplorationPlan selects them. Two feedback points route gaps back to the
responsible engine instead of restarting: the retrieval engine's Needs (after retrieval) and the validator's
missing coverage (after validation). A revisited engine works only on the requested targets, then the flow
returns to retrieval and validation. When the validator names specific gaps (a missing implementation,
callers, an execution path) and a model is available, the gap investigator (bounded ReAct over the existing
capabilities) looks for them instead, and its findings go back through the validator. Revisits, validation
rounds, investigator rounds and investigator tool calls are all bounded, so the graph always terminates. A failing node is recorded and the flow continues with what exists.

    from graph import run_scout
    report = run_scout("path/to/repo", "Where is the session token validated and who calls it?")

Usage: python graph.py ROOT "request" [--no-llm] [--json] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from nodes.discovery_engine import discovery_engine
from nodes.evidence_validator import evidence_validator
from nodes.exploration_strategy import exploration_strategy, plan_for
from nodes.gap_investigator import gap_investigator, open_gaps
from nodes.knowledge_engine import knowledge_engine
from nodes.retrieval_engine import retrieval_engine
from nodes.scout_report import scout_report
from nodes.structural_engine import structural_engine
from nodes.task_understanding import heuristic, task_understanding
from state import ENGINE_ORDER, RepoProfile, ScoutConfig, ScoutReport, ScoutState

ENGINE_NODE = {"discovery": "discovery_engine", "structural": "structural_engine", "knowledge": "knowledge_engine",
               "retrieval": "retrieval_engine"}


# ---------- failure handling ----------
def _guard(name: str, fn):
    """Run a node; on an exception record the error and return a usable fallback where one exists."""
    def node(state: ScoutState) -> dict:
        try:
            return fn(state)
        except Exception as e:  # noqa: BLE001 - one failing node must not lose the whole exploration
            update: dict = {"errors": [f"{name}: {type(e).__name__}: {str(e)[:300]}"], "history": [f"{name}: failed"]}
            if name == "task_understanding":
                update["task"] = heuristic(state["request"])
            elif name == "exploration_strategy" and state.get("task"):
                update["plan"] = plan_for(state["task"], RepoProfile(root=state["root"], file_count=0, is_git=False),
                                          state["config"])
            elif name == "scout_report":
                task = state.get("task") or heuristic(state["request"])
                update["report"] = ScoutReport(request=state["request"], objective=task.objective,
                                               task_types=list(task.task_types), summary="Report generation failed.",
                                               evidence=state["validated"].items if state.get("validated") else [],
                                               limitations=[f"error: {e}" for e in state.get("errors", [])] + update["errors"])
            return update
    return node


# ---------- routing ----------
def _next_engine(state: ScoutState, after: str) -> str:
    """The next engine the plan selected after `after` (retrieval always runs)."""
    planned = state["plan"].engines if state.get("plan") else ENGINE_ORDER
    start = ENGINE_ORDER.index(after) + 1 if after in ENGINE_ORDER else 0
    for e in ENGINE_ORDER[start:]:
        if e in planned or e == "retrieval":
            return ENGINE_NODE[e]
    return ENGINE_NODE["retrieval"]


def route_after_strategy(state: ScoutState) -> str:
    return _next_engine(state, "")


def route_after_engine(engine: str):
    def route(state: ScoutState) -> str:
        if state.get("revisiting"):  # a feedback revisit: hand the new findings straight to retrieval
            return ENGINE_NODE["retrieval"]
        return _next_engine(state, engine)
    return route


def _key(n) -> str:
    return f"{n.engine}:{','.join(sorted(n.targets))}"


def _choose(state: ScoutState, needs, allowed: set[str]) -> tuple[str | None, list]:
    """First need whose engine is allowed, planned, has revisits left and was not already tried with the
    same targets (a revisit that found nothing would find nothing again)."""
    cfg, retries, tried = state["config"], state.get("retries", {}), set(state.get("tried", []))
    planned = set(state["plan"].engines) if state.get("plan") else set(ENGINE_ORDER)
    for n in needs:
        if n.engine in allowed and (n.engine in planned or n.engine in ("discovery", "retrieval")) \
                and retries.get(n.engine, 0) < cfg.max_revisits_per_engine and _key(n) not in tried:
            return n.engine, [m for m in needs if m.engine == n.engine and _key(m) not in tried]
    return None, []


def retrieval_feedback(state: ScoutState) -> dict:
    """Retrieval asked for more exploration: schedule a bounded revisit of the engine it named."""
    needs = state["retrieval"].needs if state.get("retrieval") else []
    engine, pending = _choose(state, needs, {"discovery", "structural", "knowledge"})
    if engine is None:
        return {"revisiting": False, "pending": []}
    retries = dict(state.get("retries", {}))
    retries[engine] = retries.get(engine, 0) + 1
    return {"revisiting": True, "pending": pending, "retries": retries, "tried": [_key(n) for n in pending],
            "history": [f"feedback: retrieval -> {engine} ({pending[0].reason}; targets {pending[0].targets[:4]})"]}


def route_retrieval_feedback(state: ScoutState) -> str:
    if state.get("revisiting") and state.get("pending"):
        return ENGINE_NODE[state["pending"][0].engine]
    return "evidence_validator"


def validation_feedback(state: ScoutState) -> dict:
    """Evidence is insufficient: send the gap to the responsible engine, within the round limit."""
    val, cfg = state.get("validated"), state["config"]
    cycles, rounds = state.get("cycles", 0), state.get("investigations", 0)
    if val is not None and not val.sufficient and cfg.use_llm and rounds < cfg.max_investigations:
        gaps = open_gaps(state)
        if gaps:  # specific gaps: investigate them instead of repeating the original strategy
            return {"investigate": True, "revisiting": False, "pending": [], "investigations": rounds + 1,
                    "history": [f"feedback: validation -> gap_investigator ({', '.join(g.id for g in gaps)})"]}
    if val is None or val.sufficient or cycles >= cfg.max_validation_cycles:
        return {"investigate": False, "revisiting": False, "pending": []}
    engine, pending = _choose(state, val.missing, set(ENGINE_ORDER))
    if engine is None:
        return {"investigate": False, "revisiting": False, "pending": [],
                "history": ["feedback: gaps remain but no revisits left"]}
    retries = dict(state.get("retries", {}))
    retries[engine] = retries.get(engine, 0) + 1
    return {"investigate": False, "revisiting": True, "pending": pending, "retries": retries, "cycles": cycles + 1,
            "tried": [_key(n) for n in pending],
            "history": [f"feedback: validation -> {engine} ({pending[0].reason}; targets {pending[0].targets[:4]})"]}


def route_validation_feedback(state: ScoutState) -> str:
    if state.get("investigate"):
        return "gap_investigator"
    if state.get("revisiting") and state.get("pending"):
        return ENGINE_NODE[state["pending"][0].engine]
    return "scout_report"


# ---------- graph ----------
def build_scout_graph():
    g = StateGraph(ScoutState)
    for name, fn in [("task_understanding", task_understanding), ("exploration_strategy", exploration_strategy),
                     ("discovery_engine", discovery_engine), ("structural_engine", structural_engine),
                     ("knowledge_engine", knowledge_engine), ("retrieval_engine", retrieval_engine),
                     ("evidence_validator", evidence_validator), ("gap_investigator", gap_investigator),
                     ("scout_report", scout_report)]:
        g.add_node(name, _guard(name, fn))
    g.add_node("retrieval_feedback", retrieval_feedback)
    g.add_node("validation_feedback", validation_feedback)

    engines = list(ENGINE_NODE.values())
    g.add_edge(START, "task_understanding")
    g.add_edge("task_understanding", "exploration_strategy")
    g.add_conditional_edges("exploration_strategy", route_after_strategy, engines)
    for engine in ("discovery", "structural", "knowledge"):
        g.add_conditional_edges(ENGINE_NODE[engine], route_after_engine(engine), engines)
    g.add_edge("retrieval_engine", "retrieval_feedback")
    g.add_conditional_edges("retrieval_feedback", route_retrieval_feedback, engines + ["evidence_validator"])
    g.add_edge("evidence_validator", "validation_feedback")
    g.add_conditional_edges("validation_feedback", route_validation_feedback,
                            engines + ["gap_investigator", "scout_report"])
    g.add_edge("gap_investigator", "evidence_validator")
    g.add_edge("scout_report", END)
    return g.compile()


def run_scout(root: str | Path, request: str, config: ScoutConfig | None = None) -> ScoutReport:
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"not a directory: {root}")
    if not request.strip():
        raise ValueError("empty request")
    state = build_scout_graph().invoke(
        {"request": request, "root": str(root), "config": config or ScoutConfig(), "retries": {}, "cycles": 0,
         "revisiting": False, "pending": [], "tried": [],
         "investigate": False, "investigations": 0, "history": [], "capabilities_used": [], "errors": [], "warnings": []},
        {"recursion_limit": 80})
    return state["report"]


def _print(report: ScoutReport) -> None:
    print(f"# Scout Report\n\n**Objective:** {report.objective}\n**Task types:** {', '.join(report.task_types)}\n")
    print(f"## Summary\n{report.summary}\n\n## Findings")
    for f in report.findings:
        print(f"- {f.statement}  [{', '.join(f.evidence_ids)}]")
    if report.execution_flow:
        print("\n## Execution flow")
        for i, s in enumerate(report.execution_flow, 1):
            print(f"{i}. {s.step}  [{', '.join(s.evidence_ids)}]")
    print("\n## Relevant files")
    for f in report.relevant_files[:15]:
        print(f"- {f['path']} ({f['basis']}): {'; '.join(f['why'][:2])}")
    print("\n## Evidence")
    for e in report.evidence[:15]:
        loc = f"{e.path}:{e.start_line}-{e.end_line}" if e.start_line else (e.path or "")
        print(f"- [{e.id}] {e.kind} {loc} ({e.status}, {e.confidence}): {e.claim}")
    if report.missing_context:
        print("\n## Missing context")
        for m in report.missing_context:
            print(f"- {m}")
    print("\n## Exploration")
    for h in report.exploration.get("history", []):
        print(f"- {h}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Explore a repository for a coding task and write a Scout Report.")
    ap.add_argument("root")
    ap.add_argument("request")
    ap.add_argument("--no-llm", action="store_true", help="deterministic task reading and report prose")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    ap.add_argument("--out", help="also write the JSON report to this file")
    a = ap.parse_args(argv)
    report = run_scout(a.root, a.request, ScoutConfig(use_llm=not a.no_llm))
    data = report.model_dump(mode="json")
    if a.out:
        Path(a.out).write_text(json.dumps(data, indent=2), encoding="utf-8")
    if a.json:
        print(json.dumps(data, indent=2))
    else:
        _print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
