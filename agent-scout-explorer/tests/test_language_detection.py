import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from language_detection import EnryError, EnryUnavailable, detect_file, files_by_language, find_enry, language_breakdown  # noqa: E402

try:
    find_enry()
    _enry = True
except EnryUnavailable:
    _enry = False
pytestmark = [pytest.mark.skipif(not _enry, reason="enry not installed"),
              pytest.mark.skipif(not (shutil.which("fd") or shutil.which("fdfind")), reason="fd not installed")]


@pytest.fixture
def repo(tmp_path):
    files = {
        "src/app.py": "def main():\n    return 1\n" * 10,
        "src/server.go": "package main\n\nfunc main() {}\n",
        "scripts/run": "#!/usr/bin/env bash\necho hi\n",       # no extension: shebang decides
        "README.md": "# Title\n",                             # documentation: never counted
        "notes.md": "# Notes\n",
        "build/gen.py": "x = 1\n",                               # gitignored
        "node_modules/lib/index.js": "module.exports = 1\n",     # vendored
    }
    for p, text in files.items():
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text(text, encoding="utf-8", newline="\n")
    (tmp_path / ".gitignore").write_text("build/\n")
    (tmp_path / ".git").mkdir()
    return tmp_path


def test_files_by_language_honors_gitignore_and_vendoring(repo):
    assert files_by_language(repo) == {"Go": ["src/server.go"], "Python": ["src/app.py"], "Shell": ["scripts/run"]}
    assert "build/gen.py" in files_by_language(repo, respect_gitignore=False)["Python"]


def test_prose_and_programming_filters(repo):
    assert files_by_language(repo, include_prose=True)["Markdown"] == ["notes.md"]
    assert "Markdown" not in files_by_language(repo, programming_only=True)


def test_breakdown_is_by_bytes(repo):
    shares = language_breakdown(repo)
    assert shares[0].language == "Python" and {s.language for s in shares} == {"Python", "Go", "Shell"}
    assert shares[0].files == 1 and shares[0].bytes == (repo / "src/app.py").stat().st_size
    assert abs(sum(s.percentage for s in shares) - 100) < 0.05


def test_detect_file(repo):
    f = detect_file(repo / "scripts/run")
    assert (f.language, f.type, f.total_lines) == ("Shell", "Text", 2)
    (repo / "blob.bin").write_bytes(b"\x00\x01\x02")
    assert detect_file(repo / "blob.bin").language is None
    with pytest.raises(EnryError):
        detect_file(repo / "missing.py")
    with pytest.raises(EnryError):
        files_by_language(repo / "missing")
