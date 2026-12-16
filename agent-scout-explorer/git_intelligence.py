"""Git intelligence with GitPython: commits, diffs and the history of files and lines.

    gi = GitIntelligence("path/to/repo")
    gi.commits(path="src/api", since="3 months ago")       # who changed what, with line stats
    gi.commit("a1b2c3d", patch=True)                       # one commit's file changes and hunks
    gi.diff("main")                                        # main vs the working tree (staged + unstaged)
    gi.file_history("src/app.py")                          # every commit, across renames
    gi.line_history("src/app.py", 40, 60)                  # commits that changed those lines (git log -L)
    gi.blame("src/app.py", 40, 60)                         # who last wrote each line range
    gi.hotspots(since="6 months ago")                      # files changed most (commits, churn, authors)
    gi.co_changes("src/app.py")                            # files that usually change together with it
    gi.changed_since("HEAD~5")                             # for incremental indexing: what to re-index

GitPython gives the object model (commits, diffs, blame); bulk history is one `git log --numstat -z` pass
through GitPython's git command wrapper, so analyses of thousands of commits take seconds, not one diff
process per commit. Paths are relative to the repository's top-level folder, with "/".
History-wide analyses follow renames: a file's older names count towards its current name.

Usage: python git_intelligence.py ROOT [--hotspots] [--history PATH] [--commit REV] [--json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import git
from git import Repo

_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"  # git's built-in empty tree: "parent" of a root commit
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.M)
_FIELDS = ["%H", "%h", "%an", "%ae", "%aI", "%P", "%s"]
_FORMAT = "%x1e" + "%x1f".join(_FIELDS)


class GitError(RuntimeError):
    pass


@dataclass
class FileStat:
    path: str
    insertions: int | None  # None: binary
    deletions: int | None
    old_path: str | None = None  # set when renamed


@dataclass
class Commit:
    sha: str
    short: str
    author: str
    email: str
    date: str  # ISO 8601 with the author's timezone
    parents: list[str]
    summary: str
    files: list[FileStat] = field(default_factory=list)

    @property
    def insertions(self) -> int:
        return sum(f.insertions or 0 for f in self.files)

    @property
    def deletions(self) -> int:
        return sum(f.deletions or 0 for f in self.files)

    def to_dict(self) -> dict:
        return asdict(self) | {"insertions": self.insertions, "deletions": self.deletions}


@dataclass
class FileChange:
    path: str
    change: str             # A added, D deleted, M modified, R renamed, T type changed
    old_path: str | None
    insertions: int
    deletions: int
    binary: bool
    hunks: list[dict]       # {"old_start", "old_lines", "new_start", "new_lines"}
    patch: str | None = None


@dataclass
class BlameRange:
    start_line: int
    end_line: int
    sha: str
    author: str
    date: str
    summary: str


class GitIntelligence:
    def __init__(self, root: str | Path):
        try:
            self.repo = Repo(root, search_parent_directories=True)
        except (git.InvalidGitRepositoryError, git.NoSuchPathError) as e:
            raise GitError(f"not a git repository: {root}") from e
        if self.repo.bare:
            raise GitError(f"bare repository has no working tree: {root}")
        self.root = Path(self.repo.working_tree_dir)
        self.shallow = (Path(self.repo.git_dir) / "shallow").exists()  # history is cut off: say so in results

    # ---------- commits ----------
    def commits(self, *, rev: str = "HEAD", path: str | None = None, since: str | None = None,
                until: str | None = None, author: str | None = None, grep: str | None = None,
                max_count: int | None = 100, no_merges: bool = False) -> list[Commit]:
        """Commits newest first, with per-file line stats. since/until take git dates ("2 weeks ago",
        "2026-01-31"); author and grep are regexes on author and message."""
        args = []
        for flag, value in (("--since", since), ("--until", until), ("--author", author), ("--grep", grep)):
            if value:
                args.append(f"{flag}={value}")
        if max_count:
            args.append(f"--max-count={max_count}")
        if no_merges:
            args.append("--no-merges")
        return self._log(rev, args, [self._rel(path)] if path else [])

    def commit(self, rev: str = "HEAD", *, patch: bool = False) -> dict:
        """One commit: metadata, full message, and its file changes (against its first parent)."""
        c = self._commit(rev)
        # parent.diff(child) runs old -> new; root commits diff from the empty tree (c.diff(NULL_TREE) comes
        # out reversed in GitPython, even with R=True)
        parent = c.parents[0] if c.parents else git.Tree(self.repo, bytes.fromhex(_EMPTY_TREE))
        return {"sha": c.hexsha, "short": c.hexsha[:7], "author": c.author.name, "email": c.author.email,
                "date": c.authored_datetime.isoformat(), "committer": c.committer.name,
                "parents": [p.hexsha for p in c.parents], "message": c.message.strip(),
                "files": [asdict(f) for f in self._changes(parent.diff(c, create_patch=True), patch)]}

    # ---------- diffs ----------
    def diff(self, a: str = "HEAD", b: str | None = None, *, paths: list[str] | None = None,
             patch: bool = True, staged_only: bool = False) -> list[FileChange]:
        """Changes from a to b. b=None: to the working tree (staged and unstaged; staged_only: the index).
        Untracked files are not included (see changed_since)."""
        ca = self._commit(a)
        paths = [self._rel(p) for p in paths] if paths else None
        if b is not None:
            d = ca.diff(self._commit(b), paths=paths, create_patch=True)
        elif staged_only:
            d = self.repo.index.diff(ca, paths=paths, create_patch=True, R=True)  # R: commit -> index
        else:
            d = ca.diff(None, paths=paths, create_patch=True)  # commit -> working tree (includes staged)
        return self._changes(d, patch)

    def changed_since(self, rev: str) -> dict[str, list]:
        """Files that differ between rev and the current working tree, including uncommitted and untracked
        files: what an index built at rev must re-process. Renames are (old, new) pairs."""
        out = self.repo.git.diff("--name-status", "-z", "-M", rev, "--")
        tokens = out.split("\0")
        res: dict[str, list] = {"added": [], "modified": [], "deleted": [], "renamed": []}
        i = 0
        while i < len(tokens) - 1:
            status = tokens[i]
            if status.startswith(("R", "C")):
                old, new = tokens[i + 1], tokens[i + 2]
                res["renamed" if status[0] == "R" else "added"].append((old, new) if status[0] == "R" else new)
                i += 3
                continue
            key = {"A": "added", "D": "deleted"}.get(status[:1], "modified")
            res[key].append(tokens[i + 1])
            i += 2
        res["added"] += self.repo.untracked_files
        return {k: sorted(v) for k, v in res.items()}

    # ---------- history of a file and of lines ----------
    def file_history(self, path: str, *, max_count: int | None = 100) -> list[Commit]:
        """Commits that changed a file, newest first, following renames (FileStat.path is its name then)."""
        args = ["--follow"] + ([f"--max-count={max_count}"] if max_count else [])
        return self._log("HEAD", args, [self._rel(path)])

    def line_history(self, path: str, start: int, end: int, *, max_count: int = 20,
                     patch: bool = False) -> list[dict]:
        """Commits that changed lines start..end of path (as they are now), newest first: how this code
        evolved. Uses git log -L, which follows the lines as they move within the file."""
        rel = self._rel(path)
        if not 1 <= start <= end:
            raise GitError(f"bad line range {start}-{end}")
        out = self.repo.git.log(f"-L{start},{end}:{rel}", f"--max-count={max_count}",
                                f"--format=%x1e{'%x1f'.join(_FIELDS)}%x1d")
        result = []
        for chunk in out.split("\x1e")[1:]:
            head, _, body = chunk.partition("\x1d")
            sha, short, an, ae, date, parents, summary = head.split("\x1f")
            item = {"sha": sha, "short": short, "author": an, "date": date, "summary": summary,
                    "hunks": [_hunk(m) for m in _HUNK.finditer(body)]}
            if patch:
                item["patch"] = body.strip()
            result.append(item)
        return result

    def blame(self, path: str, start: int | None = None, end: int | None = None, *,
              rev: str = "HEAD") -> list[BlameRange]:
        """Who last changed each line range of a file (at rev), oldest line first."""
        rel = self._rel(path)
        kwargs = {"L": f"{start},{end or ''}"} if start else {}
        try:
            entries = list(self.repo.blame_incremental(rev, rel, **kwargs))
        except git.GitCommandError as e:
            raise GitError(f"cannot blame {rel} at {rev}: {e.stderr.strip()}") from e
        out = [BlameRange(e.linenos.start, e.linenos.stop - 1, e.commit.hexsha, e.commit.author.name,
                          e.commit.authored_datetime.isoformat(), e.commit.summary) for e in entries]
        return sorted(out, key=lambda r: r.start_line)

    def ownership(self, path: str, *, rev: str = "HEAD") -> list[dict]:
        """Share of a file's current lines last written by each author (from blame)."""
        lines = Counter()
        for r in self.blame(path, rev=rev):
            lines[r.author] += r.end_line - r.start_line + 1
        total = sum(lines.values()) or 1
        return [{"author": a, "lines": n, "share": round(n / total, 3)} for a, n in lines.most_common()]

    # ---------- repository-wide analysis ----------
    def hotspots(self, *, since: str | None = None, path: str | None = None, top: int = 20,
                 existing_only: bool = True) -> list[dict]:
        """Files changed most often: commits, churn (lines added + deleted), distinct authors, last change.
        Frequently and recently changed files are where bugs and review effort concentrate."""
        stats: dict[str, dict] = {}
        for c in self._history(since, path):
            for f in c.files:
                s = stats.setdefault(f.path, {"path": f.path, "commits": 0, "churn": 0, "authors": set(),
                                              "last_changed": c.date, "last_sha": c.short})
                s["commits"] += 1
                s["churn"] += (f.insertions or 0) + (f.deletions or 0)
                s["authors"].add(c.author)
        current = self._tracked() if existing_only else None
        rows = [s | {"authors": len(s["authors"])} for p, s in stats.items() if current is None or p in current]
        rows.sort(key=lambda r: (-r["commits"], -r["churn"], r["path"]))
        return rows[:top]

    def co_changes(self, path: str | None = None, *, since: str | None = None, min_count: int = 3,
                   top: int = 20, max_files_per_commit: int = 30) -> list[dict]:
        """Files that change together (logical coupling), which imports cannot show: code and its tests,
        config and its readers, copy-pasted twins. With path: files that change with that file.
        count = commits touching both; confidence = count / commits touching the first file.
        Commits touching more than max_files_per_commit files (mass renames, formatting) are ignored."""
        target = self._rel(path) if path else None
        touched: Counter = Counter()
        pairs: Counter = Counter()
        for c in self._history(since, None):
            files = sorted({f.path for f in c.files})
            if not files or len(files) > max_files_per_commit:
                continue
            touched.update(files)
            if target:
                if target in files:
                    pairs.update((target, f) for f in files if f != target)
            else:
                pairs.update(combinations(files, 2))
        current = self._tracked()
        rows = []
        for (a, b), n in pairs.items():
            if n < min_count or a not in current or b not in current:
                continue
            if not target and touched[b] > touched[a]:  # report from the rarer file's point of view
                a, b = b, a
            rows.append({"file": a, "with": b, "count": n, "confidence": round(n / touched[a], 3)})
        rows.sort(key=lambda r: (-r["count"], -r["confidence"], r["file"], r["with"]))
        return rows[:top]

    def authors(self, *, since: str | None = None, path: str | None = None) -> list[dict]:
        """Contributors by commits, with lines added/deleted and first/last commit date."""
        by: dict[str, dict] = {}
        for c in self._history(since, path):
            a = by.setdefault(c.author, {"author": c.author, "commits": 0, "insertions": 0, "deletions": 0,
                                         "first": c.date, "last": c.date})
            a["commits"] += 1
            a["insertions"] += c.insertions
            a["deletions"] += c.deletions
            a["first"] = c.date  # history is newest first
        return sorted(by.values(), key=lambda a: (-a["commits"], a["author"]))

    def summary(self) -> dict:
        head = None if not self.repo.head.is_valid() else self.repo.head.commit
        try:
            branch = self.repo.active_branch.name
        except TypeError:
            branch = None  # detached HEAD
        count = int(self.repo.git.rev_list("--count", "HEAD")) if head else 0
        first = self.repo.git.log("--reverse", "--format=%aI", "--max-parents=0").splitlines()[0] if head else None
        return {"root": str(self.root), "branch": branch, "head": head.hexsha[:7] if head else None,
                "commits": count, "shallow": self.shallow, "first_commit": first,
                "last_commit": head.authored_datetime.isoformat() if head else None,
                "dirty": self.repo.is_dirty(untracked_files=True), "untracked": len(self.repo.untracked_files),
                "branches": [b.name for b in self.repo.branches], "tags": len(self.repo.tags)}

    # ---------- internals ----------
    def _log(self, rev: str, args: list[str], paths: list[str]) -> list[Commit]:
        try:
            out = self.repo.git.log(rev, "-z", "--numstat", "-M", f"--format={_FORMAT}", *args, "--", *paths)
        except git.GitCommandError as e:
            raise GitError(e.stderr.strip() or str(e)) from e
        return _parse_log(out)

    def _history(self, since: str | None, path: str | None) -> list[Commit]:
        """All commits (newest first) with stats, every older name of a renamed file mapped to its newest."""
        commits = self._log("HEAD", ["--no-merges"] + ([f"--since={since}"] if since else []),
                            [self._rel(path)] if path else [])
        newest: dict[str, str] = {}  # older name -> current name
        for c in commits:
            for f in c.files:
                f.path = newest.get(f.path, f.path)
                if f.old_path:
                    newest[f.old_path] = f.path
        return commits

    def _tracked(self) -> set[str]:
        return set(self.repo.git.ls_files("-z").split("\0")) - {""}

    def _commit(self, rev: str):
        try:
            return self.repo.commit(rev)
        except (git.BadName, ValueError, git.GitCommandError) as e:
            raise GitError(f"unknown revision: {rev}") from e

    def _rel(self, path: str) -> str:
        """Repository-relative "/" path from a relative or absolute path."""
        p = Path(path)
        if p.is_absolute():
            try:
                p = p.resolve().relative_to(self.root.resolve())
            except ValueError as e:
                raise GitError(f"{path} is outside the repository {self.root}") from e
        return p.as_posix()

    @staticmethod
    def _changes(diffs, patch: bool) -> list[FileChange]:
        """GitPython Diff objects (old -> new) -> FileChange. change_type is unset when patches are created,
        so the kind of change comes from the new/deleted/renamed flags."""
        out = []
        for d in diffs:
            text = d.diff.decode("utf-8", "replace") if isinstance(d.diff, bytes) else (d.diff or "")
            lines = text.splitlines()
            change = "A" if d.new_file else "D" if d.deleted_file else "R" if d.renamed_file else \
                "T" if d.a_mode and d.b_mode and d.a_mode != d.b_mode else "M"
            out.append(FileChange(
                path=d.a_path if change == "D" else d.b_path, change=change,
                old_path=d.a_path if change == "R" else None,
                insertions=sum(1 for l in lines if l.startswith("+") and not l.startswith("+++")),
                deletions=sum(1 for l in lines if l.startswith("-") and not l.startswith("---")),
                binary=text.startswith("Binary files") or "\nBinary files" in text,
                hunks=[_hunk(m) for m in _HUNK.finditer(text)], patch=text if patch else None))
        return sorted(out, key=lambda f: f.path)


def _hunk(m) -> dict:
    return {"old_start": int(m.group(1)), "old_lines": int(m.group(2) or 1),
            "new_start": int(m.group(3)), "new_lines": int(m.group(4) or 1)}


def _parse_log(out: str) -> list[Commit]:
    """Parse `git log -z --numstat --format=<_FORMAT>`: per commit a \\x1e header, then NUL-separated
    "added\\tdeleted\\tpath" entries; a rename is "added\\tdeleted\\t" followed by old and new path."""
    commits = []
    for chunk in out.split("\x1e")[1:]:
        tokens = chunk.split("\0")
        sha, short, an, ae, date, parents, summary = tokens[0].split("\x1f", 6)
        c = Commit(sha, short, an, ae, date, parents.split() if parents else [], summary)
        i = 1
        while i < len(tokens):
            t = tokens[i].lstrip("\n")
            i += 1
            if not t:
                continue
            added, deleted, path = t.split("\t", 2)
            old = None
            if path == "":  # rename: old and new path follow
                old, path = tokens[i], tokens[i + 1]
                i += 2
            c.files.append(FileStat(path, None if added == "-" else int(added),
                                    None if deleted == "-" else int(deleted), old))
        commits.append(c)
    return commits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Analyze a git repository's commits, diffs and history.")
    ap.add_argument("root")
    ap.add_argument("--hotspots", action="store_true")
    ap.add_argument("--since")
    ap.add_argument("--history", metavar="PATH")
    ap.add_argument("--commit", metavar="REV")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    gi = GitIntelligence(a.root)
    if a.commit:
        out = gi.commit(a.commit)
    elif a.history:
        out = [c.to_dict() for c in gi.file_history(a.history)]
    elif a.hotspots:
        out = gi.hotspots(since=a.since)
    else:
        out = gi.summary() | {"hotspots": gi.hotspots(since=a.since, top=10), "authors": gi.authors(since=a.since)[:10]}
    if a.json or not isinstance(out, list):
        print(json.dumps(out, indent=2, default=str))
    else:
        for row in out:
            print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
