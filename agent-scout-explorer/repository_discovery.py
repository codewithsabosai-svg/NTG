"""Fast file and directory discovery with fd (https://github.com/sharkdp/fd).

Argument arrays only (no shell), NUL-separated output, bounded by a timeout. Paths come back
repo-relative, forward-slashed and sorted, so results are identical on Windows and POSIX.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Literal

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Dependency and build-output folders. Analyses that should never see them (knowledge_graph,
# structural_search, framework_detection) exclude them even when no .gitignore lists them.
VENDORED_DIRS = ("node_modules", "bower_components", "vendor", ".venv", "venv", "site-packages", "__pycache__",
                 "dist", "build", "target", ".next", ".nuxt", ".svelte-kit", ".turbo", ".gradle", "coverage")
_KINDS = {"file": "f", "directory": "d", "symlink": "l"}


def in_git_repo(root: str | os.PathLike) -> bool:
    """True if root or a parent folder holds .git (a folder, or a file in worktrees and submodules)."""
    root = Path(root).resolve()
    return any((p / ".git").exists() for p in (root, *root.parents))


def outside_git_args(root: str | os.PathLike) -> list[str]:
    """fd/rg flags so a project honors its own .gitignore even when it is not a git repository.
    Outside git, .gitignore files of unrelated parent folders (e.g. one in the home folder) are skipped."""
    return [] if in_git_repo(root) else ["--no-require-git", "--no-ignore-parent"]


class FdUnavailable(RuntimeError):
    """fd is not installed or not on PATH."""


class FdError(RuntimeError):
    """fd ran but failed (bad pattern, unreadable root, timeout)."""


def find_fd(executable: str | None = None) -> str:
    # Debian/Ubuntu ship the binary as "fdfind".
    exe = executable or shutil.which("fd") or shutil.which("fdfind")
    if not exe:
        raise FdUnavailable("fd not found: install it (winget install sharkdp.fd / apt install fd-find / brew install fd)")
    return exe


def discover(
    root: str | os.PathLike,
    pattern: str | None = None,
    *,
    glob: bool = False,
    kind: Literal["file", "directory", "symlink"] | None = None,
    extensions: Iterable[str] = (),
    exclude: Iterable[str] = (),
    max_depth: int | None = None,
    hidden: bool = False,
    no_ignore: bool = False,
    max_results: int | None = None,
    timeout: float = 30.0,
    executable: str | None = None,
) -> list[str]:
    """List paths under root matching pattern (regex, or glob if glob=True). Honors .gitignore unless no_ignore."""
    root = Path(root)
    if not root.is_dir():
        raise FdError(f"not a directory: {root}")
    # .git internals are never repository content; fd lists them under --hidden.
    # shortcut: tracked files that also match .gitignore (force-added) are missed; use `git ls-files` if exact tracking matters.
    args = [find_fd(executable), "--print0", "--color", "never", "--strip-cwd-prefix", "--exclude", ".git",
            *outside_git_args(root)]
    if glob:
        args.append("--glob")
    if kind:
        args += ["--type", _KINDS[kind]]
    for ext in extensions:
        args += ["--extension", ext.lstrip(".")]
    for pat in exclude:
        args += ["--exclude", pat]
    if max_depth is not None:
        args += ["--max-depth", str(max_depth)]
    if hidden:
        args.append("--hidden")
    if no_ignore:
        args.append("--no-ignore")
    if max_results is not None:
        args += ["--max-results", str(max_results)]
    # "--" so a pattern like "--exec=x" can never become a flag.
    args += ["--", pattern or ""]

    try:
        proc = subprocess.run(args, cwd=root, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL,
                              shell=False, creationflags=_NO_WINDOW)
    except subprocess.TimeoutExpired as e:
        raise FdError(f"fd timed out after {timeout}s") from e
    if proc.returncode != 0:
        raise FdError(proc.stderr.decode("utf-8", "replace").strip() or f"fd exited {proc.returncode}")

    paths = {os.fsdecode(p).replace("\\", "/").rstrip("/") for p in proc.stdout.split(b"\0") if p}
    return sorted(paths)
