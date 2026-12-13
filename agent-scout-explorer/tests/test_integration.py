"""Sprint 7: Scout reused by other agents — workspaces (caching, freshness, failures), MCP, LangChain/LangGraph."""
import http.server
import json
import os
import shutil
import sys
import threading

import anyio
import pytest

from scout.exploration import ExplorationBudget, LLMError, OpenAIClient, ScriptedLLM
from scout.exploration.integrations import langchain_tools, scout_node
from scout.exploration.mcp_server import ScoutMCP, build_server
from scout.exploration.tools import Workspace

from conftest import snapshot, write_tree

requires_rg = pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep (rg) not installed")

REPO = {"src/auth/login.py": "def login(user):\n    return check(user)\n\ndef check(user):\n    return bool(user)\n",
        "src/api/routes.py": "from ..auth.login import login\n\ndef handle(req):\n    return login(req)\n"}


def ws_for(tmp_path, **kw):
    repo = write_tree(tmp_path / "repo", REPO)
    return repo, Workspace(str(repo), freshness_seconds=0, cache_dir=str(tmp_path / "cache"), **kw)


# ---------------- workspace: caching, freshness, failure handling ----------------
def test_workspace_sees_edits_and_reuses_unchanged_files(tmp_path):
    repo, ws = ws_for(tmp_path)
    before = snapshot(repo)
    r = ws.call("find_symbols", {"name": "login"})
    assert r["status"] == "ok" and r["evidence"][0]["path"] == "src/auth/login.py" and r["evidence"][0]["start_line"] == 1
    assert ws.call("find_symbols", {"name": "logout"})["status"] == "empty"
    (repo / "src/auth/login.py").write_text(REPO["src/auth/login.py"] + "\ndef logout(user):\n    pass\n")
    r = ws.call("find_symbols", {"name": "logout"})
    assert r["status"] == "ok" and r["freshness"]["changed_files"] >= 1 and ws.refreshes == 1
    assert ws.session._index.stats.parsed == 1 and ws.session._index.stats.reused >= 1   # incremental
    (repo / "src/auth/login.py").unlink()
    assert ws.call("find_symbols", {"name": "login"})["status"] == "empty"               # deletions too
    assert set(snapshot(repo)) == set(before) - {"src\\auth\\login.py", "src/auth/login.py"}


def test_disk_index_cache_is_reused_by_a_new_process(tmp_path):
    repo, ws = ws_for(tmp_path)
    ws.call("file_outline", {"path": "src/auth/login.py"})
    assert ws.cache_file.is_file() and repo not in ws.cache_file.parents
    ws2 = Workspace(str(repo), cache_dir=str(tmp_path / "cache"))
    ws2.call("file_outline", {"path": "src/auth/login.py"})
    assert ws2.session._index.stats.parsed == 0 and ws2.session._index.stats.reused == 2
    inside = Workspace(str(repo), cache_dir=str(repo / ".cache"))          # never inside the repository
    assert inside.cache_file is None


def test_workspace_failures_are_results_and_recover(tmp_path, monkeypatch):
    repo, ws = ws_for(tmp_path)
    assert ws.call("nope", {})["status"] == "rejected"
    assert ws.call("file_outline", {"path": "../outside.py"})["status"] == "failed"
    assert ws.call("find_symbols", {"bogus": 1})["status"] == "rejected"
    real, calls = ws._index_factory, []

    def flaky(*a, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("grammar install broken")
        return real(*a, **kw)

    monkeypatch.setattr(ws, "_index_factory", flaky)
    ws.session._index_factory = flaky
    first = ws.call("find_symbols", {"name": "login"})
    assert first["status"] == "failed" and "grammar install broken" in first["error"]
    assert ws.call("find_symbols", {"name": "login"})["status"] == "ok"    # retried on the next call


# ---------------- model client: transient failures ----------------
class _Flaky(http.server.BaseHTTPRequestHandler):
    codes: list = []

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        code = _Flaky.codes.pop(0) if _Flaky.codes else 200
        body = json.dumps({"choices": [{"message": {"content": '{"ok": true}'}}]} if code == 200 else {"e": 1}).encode()
        self.send_response(code)
        if code == 429:
            self.send_header("Retry-After", "0")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def test_llm_retries_transient_errors_only(tmp_path, clean_llm_env):
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Flaky)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    env = tmp_path / "m.env"
    env.write_text(f"BASE_URL=http://127.0.0.1:{srv.server_port}/v1\nAPI_KEY=k\nMODEL=m\n")
    try:
        c = OpenAIClient(env)
        _Flaky.codes = [503, 429]
        assert c.complete([{"role": "user", "content": "x"}], stage="t", max_tokens=5, timeout=20).text == '{"ok": true}'
        _Flaky.codes = [400]
        with pytest.raises(LLMError, match="HTTP 400"):
            c.complete([{"role": "user", "content": "x"}], stage="t", max_tokens=5, timeout=20)
        _Flaky.codes = [503, 503, 503]
        with pytest.raises(LLMError, match="HTTP 503"):
            c.complete([{"role": "user", "content": "x"}], stage="t", max_tokens=5, timeout=20)
    finally:
        srv.shutdown()


# ---------------- MCP ----------------
def _mcp(server, steps):
    from mcp import Client

    async def run():
        async with Client(server) as c:
            return [await step(c) for step in steps]
    return anyio.run(run)


def _json(result):
    return json.loads(result.content[0].text)


@requires_rg
def test_mcp_server_in_memory(tmp_path):
    repo = write_tree(tmp_path / "repo", REPO)
    other = write_tree(tmp_path / "other", {"a.py": "x = 1\n"})

    def explore_llm():
        return ScriptedLLM([{"objective_summary": "login", "questions": [{"text": "Where is login?"}]}, {"strategy": "s"},
                            {"action": {"tool": "find_symbols", "args": {"name": "login"}}},
                            lambda st, m: {"question_updates": [{"question_id": "q1", "status": "answered", "answer": "login.py",
                                           "evidence_ids": [l.split()[0] for l in json.loads(m[-1]["content"].split("INPUT: ", 1)[1])["evidence_catalog"]]}],
                                           "complete": True},
                            {"summary": "found", "findings": []}])

    scout = ScoutMCP([str(repo)], freshness_seconds=0, cache_dir=str(tmp_path / "cache"), llm=explore_llm())
    tools, found, outside, bad, overview, report = _mcp(build_server(scout), [
        lambda c: c.list_tools(),
        lambda c: c.call_tool("find_callers", {"repo": str(repo), "symbol_id": "x"}),
        lambda c: c.call_tool("find_symbols", {"repo": str(other), "name": "x"}),
        lambda c: c.call_tool("find_symbols", {"repo": str(repo)}),
        lambda c: c.call_tool("scout_overview", {"repo": str(repo)}),
        lambda c: c.call_tool("scout_explore", {"repo": str(repo), "mission": "Where is login?", "format": "markdown"}),
    ])
    by = {t.name: t for t in tools.tools}
    assert {"find_symbols", "security_scan", "architecture_map", "scout_overview", "scout_explore"} <= set(by)
    assert "repo" in by["find_symbols"].input_schema["required"] and by["find_symbols"].annotations.read_only_hint
    assert found.is_error and "unknown symbol_id" in _json(found)["error"]
    assert outside.is_error and "outside the allowed roots" in _json(outside)["error"]
    assert bad.is_error and _json(bad)["status"] == "rejected"
    assert not overview.is_error and _json(overview)["workspace"]["files"] == 2
    assert not report.is_error and report.content[0].text.startswith("# Scout report")


def test_mcp_server_over_stdio(tmp_path):
    from mcp import StdioServerParameters
    repo = write_tree(tmp_path / "repo", REPO)
    params = StdioServerParameters(command=sys.executable, args=["-m", "scout.exploration.mcp_server", "--allow",
                                                                 str(repo), "--cache-dir", str(tmp_path / "cache")],
                                   cwd=os.getcwd(), env={**os.environ, "PYTHONPATH": os.getcwd()})
    tools, outline = _mcp(params, [lambda c: c.list_tools(),
                                   lambda c: c.call_tool("file_outline", {"repo": str(repo), "path": "src/auth/login.py"})])
    assert len(tools.tools) >= 18
    assert not outline.is_error and any("login" in s for s in _json(outline)["summary"]["symbols"])


# ---------------- LangChain / LangGraph ----------------
def test_langchain_tools_and_langgraph_node(tmp_path):
    from langgraph.graph import END, START, StateGraph
    from typing_extensions import TypedDict

    repo, ws = ws_for(tmp_path)
    tools = {t.name: t for t in langchain_tools(ws, include_explore=False)}
    out = json.loads(tools["scout_find_symbols"].invoke({"name": "check"}))
    assert out["status"] == "ok" and out["evidence"][0]["path"] == "src/auth/login.py"

    class S(TypedDict, total=False):
        repo: str
        mission: str
        scout_report: dict

    llm = ScriptedLLM([{"objective_summary": "x", "questions": [{"text": "Where is login?"}]}, {"strategy": "s"},
                       {"action": {"tool": "find_symbols", "args": {"name": "login"}}}],
                      default={"summary": "s", "findings": []})
    g = StateGraph(S)
    g.add_node("scout", scout_node(llm=llm, budget=ExplorationBudget(max_iterations=2)))
    g.add_edge(START, "scout")
    g.add_edge("scout", END)
    res = g.compile().invoke({"repo": str(repo), "mission": "Where is login?"})
    assert res["scout_report"]["history"][0]["tool"] == "find_symbols"
