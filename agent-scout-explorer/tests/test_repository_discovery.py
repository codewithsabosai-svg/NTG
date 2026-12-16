import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repository_discovery import FdError, discover  # noqa: E402

pytestmark = pytest.mark.skipif(not (shutil.which("fd") or shutil.which("fdfind")), reason="fd not installed")


@pytest.fixture
def repo(tmp_path):
    for p in ["src/app.py", "src/util/helpers.py", "README.md", ".hidden/secret.py", "build/out.py"]:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text("x")
    (tmp_path / ".gitignore").write_text("build/\n")
    (tmp_path / ".git").mkdir()  # fd only honors .gitignore inside a git repo
    return tmp_path


def test_files_by_extension_respects_gitignore_and_hidden(repo):
    assert discover(repo, kind="file", extensions=[".py"]) == ["src/app.py", "src/util/helpers.py"]


def test_directories_and_flags(repo):
    assert discover(repo, kind="directory") == ["src", "src/util"]
    assert "build/out.py" in discover(repo, no_ignore=True)
    assert ".hidden/secret.py" in discover(repo, hidden=True)
    (repo / ".git" / "HEAD").write_text("ref")
    assert not any(p.startswith(".git") and p != ".gitignore" for p in discover(repo, hidden=True, no_ignore=True))


def test_glob_depth_and_limits(repo):
    assert discover(repo, "*.md", glob=True) == ["README.md"]
    assert discover(repo, kind="file", max_depth=1) == ["README.md"]
    assert len(discover(repo, kind="file", max_results=1)) == 1


def test_dash_pattern_is_not_a_flag_and_bad_root_errors(repo):
    assert discover(repo, "--exec=x") == []
    with pytest.raises(FdError):
        discover(repo / "missing")


def test_gitignore_honored_outside_git(tmp_path):
    # a copied or unzipped project: .gitignore present, no .git folder
    for p in ["src/app.ts", "node_modules/lib/index.js", "out/bundle.js"]:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text("x")
    (tmp_path / ".gitignore").write_text("node_modules/\nout/\n")
    assert discover(tmp_path, kind="file") == ["src/app.ts"]


def test_parent_gitignore_ignored_outside_git(tmp_path):
    # an unrelated .gitignore above a non-git project must not hide its files
    (tmp_path / ".gitignore").write_text("*.js\n")
    (tmp_path / "proj").mkdir()
    (tmp_path / "proj" / "a.js").write_text("x")
    assert discover(tmp_path / "proj", kind="file") == ["a.js"]
