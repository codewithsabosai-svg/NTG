import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from structural_search import AstGrepError, search  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("ast-grep"), reason="ast-grep not installed")

PY = '''import os

def f(a, b):
    print(a)
    return foo(a, b=1)

class K:
    def m(self):
        print("héllo", self)
'''


@pytest.fixture
def repo(tmp_path):
    files = {
        "src/a.py": PY,
        "src/b.ts": "function g(x: number) { console.log(x); return x }\n",
        "tests/t.py": "print(1)\n",
        "build/gen.py": "print(2)\n",   # gitignored
    }
    for p, text in files.items():
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text(text, encoding="utf-8", newline="\n")
    (tmp_path / ".gitignore").write_text("build/\n")
    (tmp_path / ".git").mkdir()
    return tmp_path


def test_pattern_metavariables_and_positions(repo):
    r = search(repo, "print($A)", language="python")
    assert [(m.path, m.line, m.column, m.meta) for m in r.matches] == [
        ("src/a.py", 4, 5, {"A": "a"}), ("tests/t.py", 1, 1, {"A": "1"})]  # build/ ignored, 2-arg print not matched
    m = search(repo, "print($$$ARGS)", language="python", globs=["src/**"]).matches[1]
    assert (m.line, m.column, m.end_column) == (9, 9, 29)  # columns count characters: é is one
    assert m.meta["ARGS"][0] == '"héllo"' and m.meta["ARGS"][-1] == "self"


def test_structure_not_text(repo):
    # matches the call with a keyword argument whatever its spacing; a text search would need a regex per layout
    assert [m.text for m in search(repo, "foo($X, b=$Y)", language="python").matches] == ["foo(a, b=1)"]
    assert [m.meta["F"] for m in search(repo, "function $F($$$) { $$$ }", language="typescript").matches] == ["g"]


def test_relational_rule(repo):
    rule = {"language": "python", "rule": {"pattern": "print($$$)",
            "inside": {"kind": "function_definition", "stopBy": "end", "inside": {"kind": "class_definition", "stopBy": "end"}}}}
    r = search(repo, rule=rule)
    assert [(m.path, m.line, m.rule_id) for m in r.matches] == [("src/a.py", 9, "structural-search")]
    assert "secondary" not in r.matches[0].meta


def test_limits_and_errors(repo):
    r = search(repo, "$X", language="python", max_results=3)
    assert len(r.matches) == 3 and r.truncated
    assert search(repo, "def (", language="python").warnings  # unparseable pattern: warned, not silent
    assert search(repo, "-x", language="python").matches == []  # pattern never becomes a flag
    for kwargs in ({"pattern": "x", "rule": {"rule": {}}}, {}, {"rule": {"rule": {"pattern": "x"}}}, {"pattern": " "}):
        with pytest.raises(AstGrepError):
            search(repo, **kwargs)
    with pytest.raises(AstGrepError):
        search(repo, "x", language="no-such-lang")
    with pytest.raises(AstGrepError):
        search(repo / "missing", "x")


def test_vendored_skipped_outside_git(tmp_path):
    # no .git: ast-grep would ignore .gitignore, so vendored folders are excluded explicitly
    for p in ["src/a.py", "node_modules/pkg/b.py", "dist/c.py"]:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text("print(1)\n")
    assert [m.path for m in search(tmp_path, "print($A)", language="python").matches] == ["src/a.py"]
    everything = search(tmp_path, "print($A)", language="python", include_vendored=True).matches
    assert {m.path for m in everything} == {"src/a.py", "node_modules/pkg/b.py", "dist/c.py"}
