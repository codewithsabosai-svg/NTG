import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from code_search import RgError, search  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("rg"), reason="rg not installed")


@pytest.fixture
def repo(tmp_path):
    files = {
        "src/app.py": "import os\n\ndef main():\n    return helper()\n",
        "src/util.py": "def helper():\n    return 'Héllo'\n",
        "README.md": "Call main() to start.\n",
        "build/gen.py": "def main(): pass\n",
        ".hidden/x.py": "def main(): pass\n",
    }
    for p, text in files.items():
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text(text, encoding="utf-8")
    (tmp_path / ".gitignore").write_text("build/\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("def main(): pass\n")
    return tmp_path


def test_regex_positions_and_ignores(repo):
    r = search(repo, r"def \w+\(")
    assert [(m.path, m.line, m.column) for m in r.matches] == [("src/app.py", 3, 1), ("src/util.py", 1, 1)]
    assert r.matches[0].text == "def main():" and not r.truncated


def test_literal_case_word_and_globs(repo):
    assert [m.path for m in search(repo, "main()", literal=True).matches] == ["README.md", "src/app.py"]
    assert search(repo, "HELPER", case="sensitive").matches == []
    assert len(search(repo, "HELPER", case="insensitive").matches) == 2
    assert [m.path for m in search(repo, "main", globs=["*.md"]).matches] == ["README.md"]
    assert search(repo, "hel", word=True).matches == []


def test_column_counts_characters_not_bytes(repo):
    (repo / "u.py").write_text("x = 'é' + target\n", encoding="utf-8")
    assert search(repo, "target").matches[0].column == 11


def test_flags_limits_and_errors(repo):
    assert ".hidden/x.py" in {m.path for m in search(repo, "def main", hidden=True).matches}
    paths = {m.path for m in search(repo, "def main", hidden=True, no_ignore=True).matches}
    assert "build/gen.py" in paths and not any(p.startswith(".git/") for p in paths)
    r = search(repo, "e", max_results=2)
    assert len(r.matches) == 2 and r.truncated
    assert search(repo, "--pre=x").matches == []  # pattern never becomes a flag
    with pytest.raises(RgError):
        search(repo, "(unclosed")
    with pytest.raises(RgError):
        search(repo / "missing", "x")


def test_gitignore_honored_outside_git(tmp_path):
    for p in ["src/app.py", "node_modules/lib/index.js"]:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text("needle\n")
    (tmp_path / ".gitignore").write_text("node_modules/\n")
    assert [m.path for m in search(tmp_path, "needle").matches] == ["src/app.py"]
