"""Sprint 6: evidence verification, confidence, contradictions, categories, Markdown/JSON reports, memory."""
import json
import shutil

import pytest

from scout.exploration import ScriptedLLM, render_markdown, run_exploration
from scout.exploration.__main__ import main as cli_main

from conftest import snapshot, write_tree

requires_rg = pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep (rg) not installed")

REPO = {
    "src/auth/login.py": "import subprocess\n\ndef login(user, password):\n    check(password)\n"
                         "    return subprocess.run(user, shell=True)\n\ndef check(password):\n    return len(password) > 8\n",
    "requirements.txt": "flask\n",
    ".env": "SECRET=never-read\n",
}
Q = {"objective_summary": "login", "questions": [{"text": "Where is login implemented?"}], "success_criteria": ["found"]}


def payload(messages):
    for m in reversed(messages):
        if "INPUT: " in m["content"]:
            return json.loads(m["content"].split("INPUT: ", 1)[1])


def ids(messages, kind=None, path=None):
    out = []
    for line in payload(messages)["evidence_catalog"]:
        eid, k, loc = line.split()[:3]
        if (kind is None or k == kind) and (path is None or loc.startswith(path)):
            out.append(eid)
    return out


def answer(stage, m):
    return {"question_updates": [{"question_id": "q1", "status": "answered", "answer": "src/auth/login.py",
                                  "evidence_ids": ids(m, "excerpt")}], "complete": True}


def mission(tmp_path, report, actions=None, **kw):
    llm = ScriptedLLM([Q, {"strategy": "search"},
                       *(actions or [{"action": {"tool": "search_and_read", "args": {"patterns": ["def login"]}}}]),
                       answer, report])
    return run_exploration(str(tmp_path), "How does login work?", llm=llm, **kw), llm


@requires_rg
def test_verified_and_unverified_findings_are_explicit(tmp_path):
    write_tree(tmp_path, REPO)
    before = snapshot(tmp_path)

    def report(stage, m):
        ex = ids(m, "excerpt", "src/auth/login.py")
        return {"summary": "s", "findings": [
            {"statement": "login is defined in src/auth/login.py and runs a shell command", "evidence_ids": ex,
             "confidence": "high"},
            {"statement": "tokens are signed in src/auth/tokens.py", "evidence_ids": ex},        # file not cited
            {"statement": "passwords are hashed with bcrypt", "evidence_ids": []},                # no evidence
            {"statement": "made up", "evidence_ids": ["e_bogus"]}]}

    r, _ = mission(tmp_path, report)
    f = {x["statement"]: x for x in r["findings"]}
    ok = f["login is defined in src/auth/login.py and runs a shell command"]
    assert ok["status"] == "verified" and ok["confidence"] == "high"
    assert all(e["path"] == "src/auth/login.py" and e["lines"] and e["source_check"] == "verified" for e in ok["evidence"])
    assert f["tokens are signed in src/auth/tokens.py"]["status"] == "unverified"  # nonexistent file is not covered
    nb = f["passwords are hashed with bcrypt"]
    assert nb["status"] == "unverified" and nb["confidence"] == "low" and "cites no known evidence" in nb["issues"]
    assert f["made up"]["status"] == "unverified"
    assert r["verification"]["verified"] == 1 and r["verification"]["unverified"] == 3
    assert snapshot(tmp_path) == before


@requires_rg
def test_source_changed_after_collection_is_not_verified(tmp_path):
    write_tree(tmp_path, REPO)

    def report(stage, m):
        (tmp_path / "src/auth/login.py").write_text("def other():\n    pass\n")   # the repo changes under us
        return {"summary": "s", "findings": [{"statement": "login is defined in src/auth/login.py",
                                              "evidence_ids": ids(m, "excerpt")}]}

    r, _ = mission(tmp_path, report)
    f = r["findings"][0]
    assert f["status"] == "unverified" and f["evidence"][0]["source_check"] in ("changed", "invalid", "missing")
    assert r["verification"]["evidence_stale"] >= 1


@requires_rg
def test_contradictions_and_categories(tmp_path):
    write_tree(tmp_path, REPO)

    def report(stage, m):
        sec = ids(m, "security", "src/auth/login.py")
        return {"summary": "s", "findings": [
            {"statement": "src/auth/login.py runs subprocess with shell=True", "evidence_ids": sec},
            {"statement": "There is no requirements.txt in this project", "evidence_ids": sec},
            {"statement": "login does not run subprocess with shell", "evidence_ids": ids(m, "excerpt")}]}

    r, _ = mission(tmp_path, report, actions=[
        {"action": {"tool": "security_scan", "args": {"categories": ["command_injection"]}}},
        {"action": {"tool": "search_and_read", "args": {"patterns": ["def login"]}}}])
    f = {x["id"]: x for x in r["findings"]}
    assert f["f1"]["category"] == "security"                      # derived from the tool that produced the evidence
    assert f["f2"]["status"] == "contradicted"                    # requirements.txt exists
    assert any(c["findings"] == ["f2"] for c in r["contradictions"])
    assert any(set(c["findings"]) == {"f1", "f3"} for c in r["contradictions"])
    assert "f1" in r["findings_by_category"]["security"]


@requires_rg
def test_markdown_report(tmp_path):
    write_tree(tmp_path, REPO)

    def report(stage, m):
        return {"summary": "Login <script>alert(1)</script>", "findings": [
            {"statement": "login is defined in src/auth/login.py", "evidence_ids": ids(m, "excerpt")},
            {"statement": "unsupported guess", "evidence_ids": []}]}

    r, _ = mission(tmp_path, report)
    md = render_markdown(r)
    assert "## Verified findings" in md and "VERIFIED" in md and "src/auth/login.py:" in md
    assert "## Unverified and contradicted claims" in md and "UNVERIFIED" in md and "unsupported guess" in md
    assert "<script>" not in md


@requires_rg
def test_memory_is_reused_only_while_the_source_matches(tmp_path):
    repo, mem = tmp_path / "repo", tmp_path / "mem"
    write_tree(repo, REPO)

    def report(stage, m):
        return {"summary": "s", "findings": [{"statement": "login is defined in src/auth/login.py",
                                              "evidence_ids": ids(m, "excerpt", "src/auth/login.py")}]}

    r1, _ = mission(repo, report, memory_dir=str(mem))
    assert r1["memory"]["saved"] == 1 and len(list(mem.glob("*.json"))) == 1
    assert str(repo) not in json.dumps(r1["memory"])               # only the file name is reported

    r2, llm = mission(repo, report, memory_dir=str(mem))
    plan_input = payload(next(c for c in llm.calls if c["stage"] == "plan")["messages"])
    assert r2["memory"]["loaded"] == 1 and plan_input["prior_findings"][0]["statement"].startswith("login is defined")
    assert any(e.startswith("m") for e in plan_input["prior_findings"][0]["evidence_ids"])

    (repo / "src/auth/login.py").write_text("def login():\n    pass\n")
    r3, llm = mission(repo, report, actions=[{"action": {"tool": "list_files", "args": {}}}], memory_dir=str(mem))
    assert r3["memory"]["loaded"] == 0 and r3["memory"]["stale"] == 1
    assert any("no longer match the source" in l for l in r3["limitations"])

    r4, _ = mission(repo, report, memory_dir=str(repo / ".scout"))    # never inside the repository
    assert "memory" not in r4 and not (repo / ".scout").exists()


def test_cli_markdown_output_and_read_only(tmp_path, capsys, clean_llm_env):
    repo = tmp_path / "repo"
    write_tree(repo, REPO)
    env = tmp_path / "x.env"
    env.write_text("BASE_URL=http://127.0.0.1:9/v1\nAPI_KEY=x\nMODEL=m\n")
    base = [str(repo), "How does login work?", "--env-file", str(env), "--max-seconds", "20", "--no-memory"]
    assert cli_main(base + ["--output", str(repo / "report.md")]) == 2 and not (repo / "report.md").exists()
    out = tmp_path / "report.md"
    cli_main(base + ["--format", "markdown", "--output", str(out)])
    assert out.read_text().startswith("# Scout report") and "## Limitations" in out.read_text()
