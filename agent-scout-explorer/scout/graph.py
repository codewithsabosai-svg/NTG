"""LangGraph orchestration for Phase 1. Nodes are thin: they call services and catch failures."""
from __future__ import annotations

import os
import time
import uuid
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from .context import consolidate
from .directories import discover_directories
from .inventory import build_inventory
from .languages import detect_languages
from .manifests import discover_manifests
from .repo_fs import RepoFS
from .schemas import Limits, Mission, ScoutState

DISCOVERY_NODES = ("discover_directories", "detect_languages", "discover_manifests")


def node(name: str):
    """Time the node; turn exceptions into recorded errors so later nodes still run (partial results)."""
    def deco(fn):
        @wraps(fn)
        def run(state: ScoutState) -> dict:
            t = time.monotonic()
            try:
                out = fn(state)
            except Exception as e:
                out = {"errors": [{"node": name, "error": f"{type(e).__name__}: {e}"}]}
            out["node_timings"] = {name: round(time.monotonic() - t, 4)}
            return out
        return run
    return deco


@node("initialize_mission")
def initialize_mission(state: ScoutState) -> dict:
    raw = state.get("repo_path") or ""
    limits = state.get("limits") or Limits()
    objective = state.get("objective") or ""
    errors, valid, path = [], False, raw
    try:
        p = Path(raw).expanduser().resolve(strict=True)
        path = str(p)
        if not p.is_dir():
            errors.append({"node": "initialize_mission", "error": f"not a directory: {raw}"})
        elif not os.access(p, os.R_OK | os.X_OK):
            errors.append({"node": "initialize_mission", "error": f"not readable: {raw}"})
        else:
            valid = True
    except (OSError, RuntimeError) as e:
        errors.append({"node": "initialize_mission", "error": f"inaccessible: {raw} ({e})"})
    mission = Mission(mission_id=uuid.uuid4().hex, objective=objective, repo_path=path, valid=valid,
                      created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    warnings = [] if objective.strip() else ["empty exploration objective"]
    return {"mission": mission, "limits": limits, "errors": errors, "warnings": warnings}


@node("repository_inventory")
def repository_inventory(state: ScoutState) -> dict:
    inv = build_inventory(state["mission"].repo_path, state["limits"])
    warnings = [f"inventory truncated ({inv.truncation_reason})"] if inv.truncated else []
    return {"inventory": inv, "warnings": warnings}


@node("discover_directories")
def directories_node(state: ScoutState) -> dict:
    return {"directories": discover_directories(state["inventory"], state["limits"])}


@node("detect_languages")
def languages_node(state: ScoutState) -> dict:
    fs = RepoFS(state["mission"].repo_path)
    return {"languages": detect_languages(state["inventory"], fs, state["limits"])}


@node("discover_manifests")
def manifests_node(state: ScoutState) -> dict:
    fs = RepoFS(state["mission"].repo_path)
    report, warnings = discover_manifests(state["inventory"], fs, state["limits"])
    return {"manifests": report, "warnings": warnings}


@node("consolidate_context")
def consolidate_node(state: ScoutState) -> dict:
    return {"context": consolidate(state)}


def _after_init(state: ScoutState) -> str:
    return "repository_inventory" if state["mission"].valid else "consolidate_context"


def _after_inventory(state: ScoutState):
    return list(DISCOVERY_NODES) if state.get("inventory") else "consolidate_context"


def build_graph() -> StateGraph:
    """Uncompiled builder: later phases add nodes/edges after consolidate_context before compiling."""
    g = StateGraph(ScoutState)
    g.add_node("initialize_mission", initialize_mission)
    g.add_node("repository_inventory", repository_inventory)
    g.add_node("discover_directories", directories_node)
    g.add_node("detect_languages", languages_node)
    g.add_node("discover_manifests", manifests_node)
    g.add_node("consolidate_context", consolidate_node)
    g.add_edge(START, "initialize_mission")
    g.add_conditional_edges("initialize_mission", _after_init, ["repository_inventory", "consolidate_context"])
    g.add_conditional_edges("repository_inventory", _after_inventory, [*DISCOVERY_NODES, "consolidate_context"])
    g.add_edge(list(DISCOVERY_NODES), "consolidate_context")  # fan-in: waits for all three
    return g


def run_phase1(repo_path: str, objective: str, limits: Limits | None = None) -> ScoutState:
    app = build_graph().compile()
    return app.invoke({"repo_path": repo_path, "objective": objective, "limits": limits or Limits(),
                       "warnings": [], "errors": []})
