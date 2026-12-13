"""Sprint 5: specialized analysis tools, driven through the registry exactly as the model would call them."""
import json
import shutil
import subprocess
import time

import pytest

from scout import run_phase1
from scout.exploration import ExplorationBudget, ScriptedLLM, ToolRegistry, run_exploration
from scout.exploration.schemas import ScopeSpec
from scout.exploration.tools import Session
from scout.manifests import parse_requirements

from conftest import snapshot, write_tree

requires_rg = pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep (rg) not installed")
requires_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")

REPO = {
    "requirements.txt": "requests==2.31\nflask\nnumpy>=1.20\n",
    "src/app/db.py": "import requests\nimport os\n\nTOKEN = os.environ.get('DB_TOKEN')\nURL = os.getenv(\"DB_URL\")\n\n"
                     "def load_all(users, db):\n    for u in users:\n        for o in u.orders:\n"
                     "            db.query(o.id)\n\ndef run(cmd):\n    import subprocess\n"
                     "    return subprocess.run(cmd, shell=True)\n",
    "src/app/api.py": "from .db import load_all\nfrom ..core.models import User\n\ndef handle(req):\n"
                      "    return load_all(req.users, None)\n",
    "src/core/models.py": "from ..app.api import handle\n\nclass User:\n    pass\n",
    "src/core/crypto.py": "import hashlib\n\ndef h(x):\n    return hashlib.md5(x).hexdigest()\n",
    "config/settings.toml": "[server]\nport = 8080\npassword = \"hunter2hunter2\"\n",
    ".env.example": "DB_URL=\n",
    ".env": "DB_TOKEN=real-secret-never-read\n",
}


def call(s, reg, name, args):
    tool, parsed, err = reg.validate(s, name, args)
    assert not err, err
    return tool.handler(s, parsed, {"tool": name})


@pytest.fixture
def session(tmp_path):
    write_tree(tmp_path, REPO)
    if shutil.which("git"):
        g = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
        subprocess.run(g + ["add", "src", "requirements.txt"], check=True)
        subprocess.run(g + ["commit", "-qm", "add app"], check=True)
        (tmp_path / "src/app/db.py").write_text((tmp_path / "src/app/db.py").read_text() + "\n# tweak\n")
        subprocess.run(g + ["commit", "-qam", "fix db token=abcdefgh12345678"], check=True)
    state = run_phase1(str(tmp_path), "audit")
    return Session(state, ExplorationBudget(), time.monotonic() + 120), ToolRegistry()


def test_registry_exposes_sprint5_tools(session):
    s, reg = session
    names = {d["name"] for d in reg.definitions(s)}
    assert {"audit_dependencies", "git_history", "security_scan", "performance_hotspots", "analyze_config",
            "architecture_map"} <= names


def test_requirements_specs():
    assert parse_requirements("a==1\nb\n# c\n-r x.txt\nd>=2 ; python_version>'3'\n")["dependency_specs"] == \
        {"a": "==1", "b": "", "d": ">=2"}


def test_audit_dependencies(session):
    s, reg = session
    out = call(s, reg, "audit_dependencies", {})
    row = out.summary["rows"][0]
    assert row["manifest"] == "requirements.txt" and row["lockfile"] is False
    assert row["unpinned"] == ["flask"] and row["ranged"] == 1
    assert {"flask", "numpy"} <= set(row["possibly_unused"]) and "requests" not in row["possibly_unused"]
    und = next(v for k, v in out.summary.items() if k.startswith("imported_but_undeclared"))
    assert any(u.startswith("os ") for u in und)
    assert out.evidence and all(e.confidence == "heuristic" for e in out.evidence)
    assert s.set_scope(ScopeSpec(directories=["src"]))[0]          # root manifest still governs src/
    assert call(s, reg, "audit_dependencies", {"project_root": "."}).summary["rows"][0]["manifest"] == "requirements.txt"


@requires_git
def test_git_history_is_scoped_redacted_and_has_no_authors(session):
    s, reg = session
    out = call(s, reg, "git_history", {"path": "src/app/db.py"})
    assert out.summary["read"] == 2 and out.summary["churn"][0].startswith("src/app/db.py: 2")
    text = json.dumps(out.summary)
    assert "abcdefgh12345678" not in text and "[REDACTED]" in text
    assert "example.invalid" not in text and "untrusted commit message" in text
    with pytest.raises(Exception):
        call(s, reg, "git_history", {"path": "../outside"})
    assert s.set_scope(ScopeSpec(directories=["src/core"]))[0]
    scoped = call(s, reg, "git_history", {})
    assert all("src/app" not in c for c in scoped.summary["commits"])


@requires_rg
def test_security_scan(session):
    s, reg = session
    out = call(s, reg, "security_scan", {})
    per = out.summary["per_category"]
    assert per["command_injection"] >= 1 and per["weak_crypto"] >= 1 and per["hardcoded_secret"] >= 1
    assert ".env" in out.summary["sensitive_files_not_read"]
    assert "hunter2hunter2" not in json.dumps(out.summary) and "real-secret" not in json.dumps(out.summary)
    only = call(s, reg, "security_scan", {"categories": ["weak_crypto"]})
    assert set(only.summary["per_category"]) == {"weak_crypto"}
    _, _, err = reg.validate(s, "security_scan", {"categories": ["nope"]})
    assert err
    shown = next(d for d in reg.definitions(s) if d["name"] == "security_scan")["args"]["categories"]
    assert "weak_crypto" in shown            # the model sees the allowed values


def test_performance_hotspots(session):
    s, reg = session
    out = call(s, reg, "performance_hotspots", {"path": "."})
    top = out.summary["hotspots"][0]
    assert "load_all" in top and "query" in top and "nested 2 deep" in top


@requires_rg
def test_analyze_config_reports_keys_not_values(session):
    s, reg = session
    out = call(s, reg, "analyze_config", {})
    text = json.dumps(out.summary)
    assert "server.port" in text and "hunter2" not in text
    assert set(out.summary["env_vars_read"]) == {"DB_TOKEN", "DB_URL"}
    assert out.summary["env_vars_undocumented"] == ["DB_TOKEN"]     # .env.example documents DB_URL only


def test_architecture_map_finds_cycle(session):
    s, reg = session
    out = call(s, reg, "architecture_map", {"depth": 2})
    assert ["src/app", "src/core"] in out.summary["module_cycles"]
    assert any(c == ["src/app/api.py", "src/core/models.py"] for c in out.summary["file_cycles"])
    assert any("src/app -> src/core" in e for e in out.summary["module_edges"])


@requires_rg
def test_mission_uses_analysis_tools_read_only(tmp_path):
    write_tree(tmp_path, REPO)
    before = snapshot(tmp_path)

    def decide(stage, messages):
        return {"action": {"tool": "security_scan", "args": {}}}

    def finish(stage, messages):
        inp = json.loads(messages[-1]["content"].split("INPUT: ", 1)[1])
        eid = [c.split()[0] for c in inp["evidence_catalog"] if " security " in c][0]
        return {"question_updates": [{"question_id": "q1", "status": "answered", "answer": "shell=True in db.py",
                                      "evidence_ids": [eid]}], "complete": True}

    llm = ScriptedLLM([{"objective_summary": "security", "questions": [{"text": "Any risky code?"}],
                        "success_criteria": ["risks listed"]}, {"strategy": "scan"}, decide, finish,
                       {"summary": "risks", "findings": []}])
    r = run_exploration(str(tmp_path), "Audit security", llm=llm)
    assert r["status"] == "complete" and r["history"][0]["tool"] == "security_scan"
    assert snapshot(tmp_path) == before
    assert "real-secret" not in json.dumps(llm.calls)
