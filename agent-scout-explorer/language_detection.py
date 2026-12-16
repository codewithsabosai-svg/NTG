"""Programming-language detection with go-enry (https://github.com/go-enry/enry).

enry is a Go port of GitHub Linguist: the same languages.yml, extension/filename/shebang/modeline
strategies, heuristics and vendored/documentation/generated filters, but it runs natively on Windows.
Linguist only counts committed files, so by default results are filtered through .gitignore via fd
(repository_discovery). Install enry with: go install github.com/go-enry/enry@latest
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from repository_discovery import discover

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class EnryUnavailable(RuntimeError):
    """enry is not installed or not found."""


class EnryError(RuntimeError):
    """enry ran but failed (missing path, timeout)."""


@dataclass(frozen=True)
class LanguageShare:
    language: str
    bytes: int
    files: int
    percentage: float  # of all counted bytes, like the GitHub language bar


@dataclass(frozen=True)
class FileLanguage:
    language: str | None  # None when enry cannot tell
    type: str             # "Text" or "Binary"
    mime: str
    lines: int            # non-blank lines
    total_lines: int


def find_enry(executable: str | None = None) -> str:
    # `go install` puts binaries in ~/go/bin, which is often not on PATH.
    exe = executable or shutil.which("enry")
    if not exe:
        fallback = Path.home() / "go" / "bin" / ("enry.exe" if os.name == "nt" else "enry")
        exe = str(fallback) if fallback.is_file() else None
    if not exe:
        raise EnryUnavailable("enry not found: install Go, then `go install github.com/go-enry/enry@latest`")
    return exe


def _run(args: list[str], timeout: float, executable: str | None) -> dict | list:
    try:
        proc = subprocess.run([find_enry(executable), "-json", *args], capture_output=True, timeout=timeout,
                              stdin=subprocess.DEVNULL, shell=False, creationflags=_NO_WINDOW)
    except subprocess.TimeoutExpired as e:
        raise EnryError(f"enry timed out after {timeout}s") from e
    if proc.returncode != 0:
        raise EnryError(proc.stderr.decode("utf-8", "replace").strip() or f"enry exited {proc.returncode}")
    return json.loads(proc.stdout)


def files_by_language(
    root: str | os.PathLike,
    *,
    programming_only: bool = False,
    include_prose: bool = False,
    respect_gitignore: bool = True,
    timeout: float = 300.0,
    executable: str | None = None,
) -> dict[str, list[str]]:
    """Map each detected language to its files (repo-relative, forward-slashed, sorted).

    Default matches GitHub's language bar: programming and markup languages. include_prose adds
    Markdown/text; programming_only keeps only programming languages.
    """
    root = Path(root)
    if not root.is_dir():
        raise EnryError(f"not a directory: {root}")
    args = ["-breakdown"] + (["-prog"] if programming_only else []) + (["-all"] if include_prose else [])
    raw = _run([*args, str(root)], timeout, executable)
    keep = set(discover(root, kind="file", hidden=True)) if respect_gitignore else None
    out = {}
    for lang, paths in raw.items():
        files = sorted(p.replace("\\", "/") for p in paths)
        if keep is not None:
            files = [p for p in files if p in keep]
        if files:
            out[lang] = files
    return out


def language_breakdown(root: str | os.PathLike, **kwargs) -> list[LanguageShare]:
    """Languages by share of bytes, largest first (Linguist's own measure). Takes files_by_language's options."""
    root = Path(root)
    sizes = {lang: [(root / p).stat().st_size for p in files] for lang, files in files_by_language(root, **kwargs).items()}
    total = sum(sum(s) for s in sizes.values()) or 1
    shares = [LanguageShare(lang, sum(s), len(s), round(100 * sum(s) / total, 2)) for lang, s in sizes.items()]
    return sorted(shares, key=lambda x: (-x.bytes, x.language))


def detect_file(path: str | os.PathLike, *, timeout: float = 30.0, executable: str | None = None) -> FileLanguage:
    """Language of one file, from its name and content (shebang, modelines, heuristics).

    No vendored flag: enry's single-file mode judges it from the base name only, so it misses
    node_modules/ and similar; files_by_language does exclude vendored paths.
    """
    if not Path(path).is_file():
        raise EnryError(f"not a file: {path}")
    d = _run([str(path)], timeout, executable)
    return FileLanguage(d["language"] or None, d["type"], d["mime"], d["lines"], d["total_lines"])
