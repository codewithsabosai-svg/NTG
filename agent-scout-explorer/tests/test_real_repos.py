"""Sprint 7, day 12: exploration of real repositories. Opt-in (needs real code, and a model for missions):

    SCOUT_REAL_REPOS="<repo1><os.pathsep><repo2>" pytest tests/test_real_repos.py          # every tool, no model
    SCOUT_REAL_REPOS=... SCOUT_REAL_LLM=1 pytest tests/test_real_repos.py -s                # + real missions

Checks: no crash, evidence points at real files, budgets hold, verified findings carry re-verified source
locations, unverified ones say why, and the repository is unchanged afterwards.
"""
import json
import os
import time

import pytest

from scout.exploration import ExplorationBudget
from scout.exploration.tools import ToolRegistry, Workspace

from conftest import snapshot

REPOS = [r for r in os.environ.get("SCOUT_REAL_REPOS", "").split(os.pathsep) if r.strip()]
pytestmark = pytest.mark.skipif(not REPOS, reason="set SCOUT_REAL_REPOS to run real-repository tests")
LINE_KINDS = {"text_match", "excerpt", "symbol", "reference", "call", "security", "hotspot"}
MISSIONS = ["What are the main entry points and how is the code organized into modules?",
            "Audit this codebase for security risks and performance hotspots."]
ARGS = {"list_files": {}, "search_text": {"patterns": ["import"]}, "search_and_read": {"patterns": ["def "]},
        "find_symbols": {"name": "a", "match": "prefix"}, "file_outline": None, "find_references": {"name": "self"},
        "find_dependencies": None, "find_dependents": None, "find_callers": "sym", "find_callees": "sym",
        "audit_dependencies": {}, "git_history": {}, "security_scan": {}, "performance_hotspots": {},
        "analyze_config": {}, "architecture_map": {}}


@pytest.mark.parametrize("repo", REPOS)
def test_every_tool_on_a_real_repository(repo, tmp_path):
    before = snapshot(repo)
    ws = Workspace(repo, budget=ExplorationBudget(max_seconds=120), cache_dir=str(tmp_path))
    some_file = next((f.path for f in ws.state["inventory"].files if f.path.endswith((".py", ".ts", ".js", ".go"))), None)
    sym = None
    for name in ToolRegistry().tools:
        args = ARGS.get(name, {})
        if args is None:
            args = {"path": some_file}
        elif args == "sym":
            if sym is None:
                continue
            args = {"symbol_id": sym}
        t = time.monotonic()
        r = ws.call(name, args)
        assert time.monotonic() - t < 120, name
        assert r["status"] in ("ok", "empty", "partial", "rejected", "failed"), name
        assert "internal tool error" not in (r.get("error") or ""), (name, r.get("error"))
        for e in r.get("evidence", []):
            assert e["path"] in ("", ".") or os.path.exists(os.path.join(repo, e["path"])), (name, e["path"])
        if name == "find_symbols" and r["status"] == "ok":
            sym = r["summary"]["symbols"][0].split("symbol_id=")[1].split()[0]
    assert snapshot(repo) == before


@pytest.mark.skipif(not os.environ.get("SCOUT_REAL_LLM"), reason="set SCOUT_REAL_LLM=1 to run real missions")
@pytest.mark.parametrize("mission", MISSIONS)
@pytest.mark.parametrize("repo", REPOS)
def test_real_mission_budget_and_report_quality(repo, mission, tmp_path):
    before = snapshot(repo)
    budget = ExplorationBudget(max_seconds=240, max_tool_calls=12, max_model_calls=20, max_tokens=120_000)
    r = Workspace(repo, cache_dir=str(tmp_path)).explore(mission, budget=budget)
    used, f = r["budget"]["used"], r["findings"]
    print(f"\n{os.path.basename(repo)} | {mission[:40]} | {r['status']}/{r['termination']['reason']} | "
          f"{json.dumps(r['verification'])} | {json.dumps(used)}")
    assert r["status"] in ("complete", "partial")
    assert used["tool_calls"] <= budget.max_tool_calls and used["model_calls"] <= budget.max_model_calls
    assert used["tokens"] <= budget.max_tokens and used["seconds"] <= budget.max_seconds + 30
    verified = [x for x in f if x["status"] == "verified"]
    assert verified, "no verified finding"
    for x in verified:
        concrete = [e for e in x["evidence"] if e["location"] in ("lines", "file", "directory", "unread")]
        assert concrete and any(e["source_check"] in ("verified", "present") for e in concrete), x["id"]
        for e in concrete:
            assert os.path.exists(os.path.join(repo, e["path"]))
            if e["kind"] in LINE_KINDS and e["location"] == "lines":
                assert e["lines"], (x["id"], e)
    for x in f:
        if x["status"] != "verified":
            assert x["issues"] or x.get("contradicts"), x["id"]
    assert snapshot(repo) == before
