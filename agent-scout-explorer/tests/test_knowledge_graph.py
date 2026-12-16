import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("graphify")
from knowledge_graph import GraphError, build_graph, main  # noqa: E402

pytestmark = pytest.mark.skipif(not (shutil.which("fd") or shutil.which("fdfind")), reason="fd not installed")

FILES = {
    "app/models.py": "class Base:\n    pass\n\n\nclass User(Base):\n    def name(self):\n        return 'u'\n",
    "app/service.py": "from app.models import User\n\n\ndef load_user():\n    \"\"\"Fetch one user.\"\"\"\n    return User()\n",
    "app/api.py": "from app.service import load_user\n\n\ndef handler():\n    return load_user().name()\n",
    "web/util.ts": "export function fmt(x: number): string { return String(x); }\n",
    "web/main.ts": "import { fmt } from './util';\nconsole.log(fmt(1));\n",
    "app/jobs.py": "def run():\n    pass\n",
    "web/jobs.ts": "export function run(): void {}\n",  # same name as app/jobs.py run(): ambiguous
    "build/gen.py": "def generated():\n    pass\n",  # gitignored
    "web/bundle.js": "var a=1;" * 200,  # over max_file_bytes in the test build
}


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    root = tmp_path_factory.mktemp("kg")
    for p, text in FILES.items():
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_text(text, encoding="utf-8")
    (root / ".gitignore").write_text("build/\n")
    (root / ".git").mkdir()
    return root


@pytest.fixture(scope="module")
def kg(repo):
    before = sorted(p.relative_to(repo) for p in repo.rglob("*"))
    g = build_graph(repo, max_file_bytes=1000)
    assert sorted(p.relative_to(repo) for p in repo.rglob("*")) == before  # nothing written into the repo
    return g


def test_overview(kg):
    s = kg.summary()
    assert s["files"] == 7 and s["communities"] >= 1 and s["confidence"].get("EXTRACTED", 0) > 0
    assert not kg.find("generated")  # gitignored file not extracted
    assert not kg.find("bundle")  # over max_file_bytes: skipped
    assert kg.module_dependencies() == {"app/api.py": ["app/service.py"], "app/service.py": ["app/models.py"],
                                        "web/main.ts": ["web/util.ts"]}
    arch = kg.architecture()
    assert sum(c["size"] for c in arch) == s["nodes"] and all(c["files"] for c in arch if c["size"] > 1)
    assert kg.import_cycles() == []


def test_entity_queries(kg):
    user = kg.neighbors("User")
    assert user["node"]["file"] == "app/models.py"
    assert {"relation": "inherits", "node": "Base"} in [{k: e[k] for k in ("relation", "node")} for e in user["outgoing"]]
    assert any(e["node"] == "load_user()" for e in user["incoming"])
    steps = kg.path("handler", "User")
    assert steps and steps[0]["from"] == "handler()" and steps[-1]["to"] == "User"
    assert {h["file"] for h in kg.impact("User")} >= {"app/service.py"}
    assert kg.find("fmt")[0]["file"] == "web/util.ts"
    with pytest.raises(GraphError, match="try find"):
        kg.neighbors("zz_no_such_symbol_zz")
    with pytest.raises(GraphError, match="2 nodes share that name") as e:
        kg.neighbors("run")
    ids = [n["id"] for n in kg.find("run") if n["label"] == "run()"]
    assert len(ids) == 2 and kg.neighbors(ids[0])["node"]["id"] == ids[0]  # an id from the error resolves


def test_save_and_cache(kg, repo, tmp_path):
    kg.save(tmp_path / "graph.json")
    data = json.loads((tmp_path / "graph.json").read_text(encoding="utf-8"))
    assert len(data["nodes"]) == kg.summary()["nodes"]
    cache = tmp_path / "cache"
    build_graph(repo, cache_dir=cache)
    assert any(cache.rglob("*.json"))  # cache kept outside the repo, for faster rebuilds


def test_cli_and_errors(repo, tmp_path, capsys):
    assert main([str(repo), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["module_dependencies"]["app/api.py"] == ["app/service.py"]
    with pytest.raises(GraphError):
        build_graph(tmp_path / "missing")


def test_dependencies_excluded_without_git_or_gitignore(tmp_path):
    # neither .git nor .gitignore: node_modules must still stay out of the graph (it is what makes builds slow)
    files = {"src/app.py": "from lib import f\n\ndef main():\n    return f()\n",
             "node_modules/lib/index.js": "export function vendored() {}\n",
             ".venv/lib/site.py": "def venv_code():\n    pass\n"}
    for p, text in files.items():
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text(text, encoding="utf-8")
    kg = build_graph(tmp_path)
    assert {d.get("source_file") for _, d in kg.graph.nodes(data=True) if d.get("source_file")} == {"src/app.py"}
    everything = build_graph(tmp_path, exclude=())
    assert everything.find("vendored")  # opt back in


def test_paths_relative_to_repository_root(tmp_path):
    # all code under one folder: graphify alone would report "a.py", not "src/pkg/a.py"
    for p in ["src/pkg/a.py", "src/pkg/b.py"]:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text("from src.pkg.b import g\n\ndef f():\n    return g()\n" if p.endswith("a.py") else "def g():\n    pass\n")
    kg = build_graph(tmp_path)
    assert {d["source_file"] for _, d in kg.graph.nodes(data=True) if d.get("source_file")} == {"src/pkg/a.py", "src/pkg/b.py"}
    assert kg.find("f()")[0]["file"] == "src/pkg/a.py"
