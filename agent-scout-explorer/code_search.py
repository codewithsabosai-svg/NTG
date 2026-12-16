"""Full-text and regex code search with ripgrep (https://github.com/BurntSushi/ripgrep).

Argument arrays only (no shell), rg's --json event stream, stops at max_results and kills rg,
bounded by a timeout. Paths are repo-relative and forward-slashed; matches sorted by (path, line).
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

from repository_discovery import outside_git_args

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_CASE = {"smart": "--smart-case", "sensitive": "--case-sensitive", "insensitive": "--ignore-case"}
MAX_LINE_CHARS = 500  # minified files have megabyte "lines"; a match line is a preview, not the file


class RgUnavailable(RuntimeError):
    """ripgrep is not installed or not on PATH."""


class RgError(RuntimeError):
    """ripgrep ran but failed (invalid regex, unreadable root, timeout)."""


@dataclass(frozen=True)
class Match:
    path: str
    line: int      # 1-based
    column: int    # 1-based, in characters, of the first match on the line
    text: str      # the matched line, without its newline, cut to MAX_LINE_CHARS


@dataclass
class SearchResult:
    matches: list[Match] = field(default_factory=list)
    truncated: bool = False  # True if max_results stopped the search early


def find_rg(executable: str | None = None) -> str:
    exe = executable or shutil.which("rg")
    if not exe:
        raise RgUnavailable("rg not found: install it (winget install BurntSushi.ripgrep.MSVC / apt install ripgrep / brew install ripgrep)")
    return exe


def _data(obj: dict | None) -> bytes:
    """rg JSON carries data as {"text": utf8} or {"bytes": base64} for non-UTF-8 content."""
    if not obj:
        return b""
    if "text" in obj:
        return obj["text"].encode("utf-8", "surrogateescape")
    return base64.b64decode(obj.get("bytes", ""))


def search(
    root: str | os.PathLike,
    pattern: str,
    *,
    literal: bool = False,
    case: Literal["smart", "sensitive", "insensitive"] = "smart",
    word: bool = False,
    multiline: bool = False,
    globs: Iterable[str] = (),
    hidden: bool = False,
    no_ignore: bool = False,
    max_per_file: int | None = None,
    max_results: int | None = 1000,
    timeout: float = 30.0,
    executable: str | None = None,
) -> SearchResult:
    """Search file contents under root. pattern is a Rust regex unless literal=True.

    globs: include ("*.py") or exclude ("!tests/**") patterns, as rg --glob. Honors .gitignore unless no_ignore.
    """
    root = Path(root)
    if not root.is_dir():
        raise RgError(f"not a directory: {root}")
    if not pattern:
        raise RgError("empty pattern")
    args = [find_rg(executable), "--json", "--no-config", _CASE[case], "--glob", "!.git", *outside_git_args(root)]
    if literal:
        args.append("--fixed-strings")
    if word:
        args.append("--word-regexp")
    if multiline:
        args += ["--multiline", "--multiline-dotall"]
    for g in globs:
        args += ["--glob", g]
    if hidden:
        args.append("--hidden")
    if no_ignore:
        args.append("--no-ignore")
    if max_per_file is not None:
        args += ["--max-count", str(max_per_file)]
    # Pattern as the value of --regexp: a pattern like "--pre=x" can never become a flag.
    args += ["--regexp", pattern, "--", "."]

    env = {k: v for k, v in os.environ.items() if k != "RIPGREP_CONFIG_PATH"}
    result = SearchResult()
    timed_out = threading.Event()
    with tempfile.TemporaryFile() as errf:  # stderr spooled to disk: no pipe deadlock
        proc = subprocess.Popen(args, cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errf,
                                env=env, shell=False, creationflags=_NO_WINDOW)

        def kill():
            timed_out.set()
            proc.kill()

        timer = threading.Timer(timeout, kill)
        timer.daemon = True
        timer.start()
        try:
            for raw in proc.stdout:
                ev = json.loads(raw)
                if ev.get("type") != "match":
                    continue
                d = ev["data"]
                line_bytes = _data(d.get("lines"))
                subs = d.get("submatches") or [{"start": 0}]
                path = os.fsdecode(_data(d.get("path"))).replace("\\", "/").removeprefix("./")
                result.matches.append(Match(
                    path=path,
                    line=d.get("line_number") or 0,
                    column=len(line_bytes[:subs[0]["start"]].decode("utf-8", "replace")) + 1,
                    text=line_bytes.decode("utf-8", "replace").rstrip("\r\n")[:MAX_LINE_CHARS],
                ))
                if max_results is not None and len(result.matches) >= max_results:
                    # shortcut: rg is multi-threaded, so which matches land under the cap can vary run to run;
                    # add "--sort path" if a capped result must be deterministic (costs parallelism).
                    result.truncated = True
                    break
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdout.close()
            errf.seek(0)
            stderr = errf.read(65_536).decode("utf-8", "replace").strip()

    if timed_out.is_set():
        raise RgError(f"rg timed out after {timeout}s")
    # Exit 1 = no matches. Exit 2 with matches = some files unreadable: keep what was found.
    if not result.truncated and proc.returncode == 2 and not result.matches:
        raise RgError(stderr or "rg exited 2")
    result.matches.sort(key=lambda m: (m.path, m.line))
    return result
