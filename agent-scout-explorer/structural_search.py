"""Structural code search with ast-grep (https://ast-grep.github.io): match AST patterns, not text.

Two ways to search:
  pattern  code with metavariables: `print($A)`, `foo($$$ARGS)`, `def $F($$$): $$$` (one language's syntax)
  rule     an ast-grep rule object, for relational/composite queries (inside/has/not/all/any), e.g.
           {"language": "python", "rule": {"pattern": "print($$$)", "inside": {"kind": "class_definition", "stopBy": "end"}}}

Argument arrays only (no shell), --json=stream output, stops at max_results and kills ast-grep, bounded by a
timeout. Honors .gitignore. Lines and columns are 1-based, columns in characters (as in code_search).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

from repository_discovery import VENDORED_DIRS

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MAX_TEXT = 500


class AstGrepUnavailable(RuntimeError):
    """ast-grep is not installed or not on PATH."""


class AstGrepError(RuntimeError):
    """ast-grep ran but failed (bad rule, unreadable root, timeout)."""


@dataclass(frozen=True)
class Match:
    path: str
    line: int
    column: int
    end_line: int
    end_column: int
    text: str                                # the matched node's source, cut to MAX_TEXT
    meta: dict[str, str | list[str]]         # $A -> "text"; $$$ARGS -> ["text", ...] (separators included)
    rule_id: str | None = None


@dataclass
class SearchResult:
    matches: list[Match] = field(default_factory=list)
    truncated: bool = False                  # max_results stopped the search early
    warnings: list[str] = field(default_factory=list)  # e.g. "Pattern contains an ERROR node"


def find_ast_grep(executable: str | None = None) -> str:
    # Not "sg": on Linux that name is the shadow-utils setgroups command.
    exe = executable or shutil.which("ast-grep")
    if not exe:
        raise AstGrepUnavailable("ast-grep not found: install it (winget install ast-grep.ast-grep / "
                                 "npm i -g @ast-grep/cli / brew install ast-grep / pip install ast-grep-cli)")
    return exe


def search(
    root: str | os.PathLike,
    pattern: str | None = None,
    *,
    rule: dict | None = None,
    language: str | None = None,
    strictness: Literal["cst", "smart", "ast", "relaxed", "signature"] | None = None,
    globs: Iterable[str] = (),
    include_vendored: bool = False,
    max_results: int | None = 1000,
    timeout: float = 60.0,
    executable: str | None = None,
) -> SearchResult:
    """Find AST matches of pattern (or rule) under root.

    language: ast-grep language name (python, typescript, tsx, rust, ...); required with a rule (or set
    rule["language"]), optional with a pattern (inferred per file then). globs: include/exclude, e.g. "!tests/**".
    VENDORED_DIRS (node_modules, dist, ...) are skipped unless include_vendored.
    """
    root = Path(root)
    if not root.is_dir():
        raise AstGrepError(f"not a directory: {root}")
    if (pattern is None) == (rule is None):
        raise AstGrepError("pass exactly one of pattern or rule")
    exe = find_ast_grep(executable)
    if rule is not None:
        rule = {"id": "structural-search", **rule}
        if language:
            rule["language"] = language
        if "language" not in rule:
            raise AstGrepError("a rule needs a language")
        if strictness:
            raise AstGrepError("strictness applies to patterns; put it in the rule's pattern object instead")
        # JSON is valid YAML, which is what --inline-rules expects.
        args = [exe, "scan", f"--inline-rules={json.dumps(rule)}"]
    else:
        if not pattern.strip():
            raise AstGrepError("empty pattern")
        # --flag=value: a pattern starting with "-" can never become a flag.
        args = [exe, "run", f"--pattern={pattern}"]
        if language:
            args.append(f"--lang={language}")
        if strictness:
            args.append(f"--strictness={strictness}")
    for g in globs:
        args.append(f"--globs={g}")
    # shortcut: ast-grep has no --no-require-git, so outside a git repository it ignores .gitignore; the
    # usual offenders are excluded explicitly. Custom .gitignore entries still apply only inside git.
    if not include_vendored:
        args += [f"--globs=!**/{d}/**" for d in VENDORED_DIRS]
    args += ["--json=stream", "--color=never", "--", "."]

    result = SearchResult()
    timed_out = threading.Event()
    with tempfile.TemporaryFile() as errf:  # stderr spooled to disk: no pipe deadlock
        proc = subprocess.Popen(args, cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errf,
                                shell=False, creationflags=_NO_WINDOW)

        def kill():
            timed_out.set()
            proc.kill()

        timer = threading.Timer(timeout, kill)
        timer.daemon = True
        timer.start()
        try:
            for raw in proc.stdout:
                result.matches.append(_match(json.loads(raw)))
                if max_results is not None and len(result.matches) >= max_results:
                    # shortcut: ast-grep is multi-threaded, so which matches land under the cap can vary run to run;
                    # pass --threads=1 if a capped result must be deterministic (costs parallelism).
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
        raise AstGrepError(f"ast-grep timed out after {timeout}s")
    # Exit 1 = no matches. Anything else without matches is a real failure (bad rule, bad language, ...).
    if not result.truncated and proc.returncode not in (0, 1):
        raise AstGrepError(stderr or f"ast-grep exited {proc.returncode}")
    result.warnings = [line for line in stderr.splitlines() if line.startswith(("Warning", "Error"))]
    result.matches.sort(key=lambda m: (m.path, m.line, m.column))
    return result


def _match(d: dict) -> Match:
    r = d["range"]
    mv = d.get("metaVariables") or {}
    meta: dict[str, str | list[str]] = {k: v["text"] for k, v in (mv.get("single") or {}).items()}
    # "secondary" holds the nodes matched by relational rules (inside/has), not a user metavariable.
    meta |= {k: [x["text"] for x in v] for k, v in (mv.get("multi") or {}).items() if k != "secondary"}
    return Match(
        path=d["file"].replace("\\", "/").removeprefix("./"),
        line=r["start"]["line"] + 1, column=r["start"]["column"] + 1,
        end_line=r["end"]["line"] + 1, end_column=r["end"]["column"] + 1,
        text=d["text"][:MAX_TEXT], meta=meta, rule_id=d.get("ruleId"),
    )
