import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from git_intelligence import GitError, GitIntelligence  # noqa: E402


def git(repo, *args, date=None, author="Ada <ada@example.com>"):
    name, email = author[:-1].split(" <")
    env = os.environ | {"GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email, "GIT_COMMITTER_NAME": name,
                        "GIT_COMMITTER_EMAIL": email}
    if date:
        env |= {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
    subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=repo, env=env, check=True,
                   capture_output=True)


def write(repo, path, text):
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text, encoding="utf-8", newline="\n")


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    r = tmp_path_factory.mktemp("history")
    git(r, "init", "-q", "-b", "main")
    write(r, "app/core.py", "def total(items):\n    return sum(items)\n")
    write(r, "app/core_test.py", "assert total([1]) == 1\n")
    write(r, "old_name.py", "x = 1\n")
    write(r, "my notes.txt", "hello\n")
    git(r, "add", ".")
    git(r, "commit", "-qm", "initial", date="2026-01-01T10:00:00+00:00")
    for i in range(3):  # core.py and its test change together, three times
        write(r, "app/core.py", f"def total(items):\n    # v{i}\n    return sum(items)\n")
        write(r, "app/core_test.py", f"assert total([1]) == 1  # v{i}\n")
        git(r, "commit", "-qam", f"tweak total v{i}", date=f"2026-02-0{i + 1}T10:00:00+00:00",
            author="Bob <bob@example.com>")
    (r / "lib").mkdir()
    git(r, "mv", "old_name.py", "lib/new_name.py")
    write(r, "lib/new_name.py", "x = 1\ny = 2\n")
    git(r, "rm", "-q", "my notes.txt")
    write(r, "app/extra.py", "z = 3\n")
    git(r, "add", ".")
    git(r, "commit", "-qm", "move, delete and add", date="2026-03-01T10:00:00+00:00")
    # uncommitted state
    write(r, "app/core.py", "def total(items):\n    # v2\n    return sum(items)  # wip\n")
    write(r, "staged.py", "s = 1\n")
    git(r, "add", "staged.py")
    write(r, "untracked.py", "u = 1\n")
    return r


@pytest.fixture(scope="module")
def gi(repo):
    return GitIntelligence(repo / "app")  # any folder inside the repository works


def test_commits_and_stats(gi):
    cs = gi.commits()
    assert [c.summary for c in cs] == ["move, delete and add", "tweak total v2", "tweak total v1",
                                       "tweak total v0", "initial"]
    first = cs[-1]
    assert sorted(f.path for f in first.files) == ["app/core.py", "app/core_test.py", "my notes.txt", "old_name.py"]
    assert first.insertions == 5 and first.deletions == 0
    rename = next(f for f in cs[0].files if f.old_path)
    assert (rename.old_path, rename.path, rename.insertions) == ("old_name.py", "lib/new_name.py", 1)
    assert [c.summary for c in gi.commits(author="Bob", max_count=2)] == ["tweak total v2", "tweak total v1"]
    assert len(gi.commits(path="app/core_test.py")) == 4
    assert [c.summary for c in gi.commits(since="2026-02-15")] == ["move, delete and add"]


def test_commit_and_diff(gi):
    root = gi.commit("HEAD~4")
    assert {f["path"]: f["change"] for f in root["files"]} == {
        "app/core.py": "A", "app/core_test.py": "A", "my notes.txt": "A", "old_name.py": "A"}
    head = gi.commit("HEAD", patch=True)
    changes = {f["path"]: (f["change"], f["old_path"], f["insertions"], f["deletions"]) for f in head["files"]}
    assert changes == {"app/extra.py": ("A", None, 1, 0), "lib/new_name.py": ("R", "old_name.py", 1, 0),
                       "my notes.txt": ("D", None, 0, 1)}
    v1 = gi.commit("HEAD~2")
    core = next(f for f in v1["files"] if f["path"] == "app/core.py")
    assert core["hunks"] == [{"old_start": 1, "old_lines": 3, "new_start": 1, "new_lines": 3}]
    work = {f.path: (f.change, f.insertions, f.deletions) for f in gi.diff("HEAD")}
    assert work == {"app/core.py": ("M", 1, 1), "staged.py": ("A", 1, 0)}  # untracked not included
    assert [f.path for f in gi.diff("HEAD", staged_only=True)] == ["staged.py"]
    between = gi.diff("HEAD~4", "HEAD~1", patch=False)
    assert {f.path for f in between} == {"app/core.py", "app/core_test.py"} and between[0].patch is None
    with pytest.raises(GitError):
        gi.commit("no-such-rev")


def test_changed_since(gi):
    assert gi.changed_since("HEAD~1") == {
        "added": ["app/extra.py", "staged.py", "untracked.py"], "deleted": ["my notes.txt"],
        "modified": ["app/core.py"], "renamed": [("old_name.py", "lib/new_name.py")]}


def test_file_and_line_history(gi, repo):
    hist = gi.file_history("lib/new_name.py")
    assert [(c.summary, c.files[0].path) for c in hist] == [("move, delete and add", "lib/new_name.py"),
                                                            ("initial", "old_name.py")]  # across the rename
    lines = gi.line_history("app/core.py", 2, 2)
    # line 2 ("# v2") was born in v0: the initial commit never had it
    assert [c["summary"] for c in lines] == ["tweak total v2", "tweak total v1", "tweak total v0"]
    assert [c["summary"] for c in gi.line_history("app/core.py", 1, 1)] == ["initial"]
    assert gi.file_history(str(repo / "app" / "core.py"), max_count=1)[0].summary == "tweak total v2"  # absolute path
    with pytest.raises(GitError):
        gi.line_history("app/core.py", 5, 2)
    with pytest.raises(GitError):
        gi.file_history(str(repo.parent))  # outside the repository


def test_blame_and_ownership(gi):
    blame = gi.blame("app/core.py")
    assert [(b.start_line, b.end_line, b.author) for b in blame] == [(1, 1, "Ada"), (2, 2, "Bob"), (3, 3, "Ada")]
    assert gi.blame("app/core.py", 2, 2)[0].summary == "tweak total v2"
    assert gi.ownership("app/core.py") == [{"author": "Ada", "lines": 2, "share": 0.667},
                                           {"author": "Bob", "lines": 1, "share": 0.333}]


def test_hotspots_co_changes_authors_summary(gi):
    hot = gi.hotspots()
    assert hot[0]["path"] in ("app/core.py", "app/core_test.py") and hot[0]["commits"] == 4
    renamed = next(h for h in hot if h["path"] == "lib/new_name.py")
    assert renamed["commits"] == 2  # its old name's commit counts too
    assert "my notes.txt" not in {h["path"] for h in hot}  # deleted file
    assert "my notes.txt" in {h["path"] for h in gi.hotspots(existing_only=False)}
    pair = gi.co_changes(min_count=3)
    assert pair == [{"file": "app/core.py", "with": "app/core_test.py", "count": 4, "confidence": 1.0}]
    assert gi.co_changes("app/core_test.py", min_count=1)[0]["with"] == "app/core.py"
    authors = gi.authors()
    assert [(a["author"], a["commits"]) for a in authors] == [("Bob", 3), ("Ada", 2)]
    assert authors[0]["first"].startswith("2026-02-01") and authors[0]["last"].startswith("2026-02-03")
    s = gi.summary()
    assert (s["branch"], s["commits"], s["dirty"], s["shallow"], s["untracked"]) == ("main", 5, True, False, 1)


def test_not_a_repository(tmp_path):
    with pytest.raises(GitError):
        GitIntelligence(tmp_path)
