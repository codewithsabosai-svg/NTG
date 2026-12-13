"""Phase 2 CLI: python -m scout.retrieval <repo> -e PATTERN [...]. Runs Phase 1 discovery, then retrieval."""
from __future__ import annotations

import argparse
import json
import sys

from ..context import to_jsonable
from ..graph import run_phase1
from .schemas import FileFilter, RetrievalLimits, SearchRequest
from .service import RetrievalService


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scout.retrieval",
                                 description="Targeted, read-only search with bounded excerpts.")
    ap.add_argument("repo")
    ap.add_argument("-e", "--pattern", action="append", required=True, dest="patterns")
    ap.add_argument("--regex", action="store_true", help="treat patterns as regular expressions (default literal)")
    case = ap.add_mutually_exclusive_group()
    case.add_argument("-i", "--ignore-case", action="store_const", const="insensitive", dest="case")
    case.add_argument("-S", "--smart-case", action="store_const", const="smart", dest="case")
    for flag, dest in (("--path", "paths"), ("--dir", "directories"), ("--include", "include"),
                       ("--exclude", "exclude"), ("--lang", "languages"), ("--ext", "extensions"),
                       ("--category", "categories")):
        ap.add_argument(flag, action="append", default=[], dest=dest)
    ap.add_argument("--project", dest="project_root")
    ap.add_argument("--context", type=int, default=None, help="lines around each match")
    ap.add_argument("--max-matches", type=int, default=None)
    ap.add_argument("--max-excerpts", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--rg", default=None, help="path to the ripgrep executable (default: PATH lookup)")
    ap.add_argument("--objective", default="targeted retrieval")
    ap.add_argument("--full", action="store_true", help="emit detailed results instead of the compact context")
    a = ap.parse_args(argv)

    state = run_phase1(a.repo, a.objective)
    if not state["mission"].valid or state.get("inventory") is None:
        json.dump({"errors": state.get("errors", [])}, sys.stdout, indent=2)
        print()
        return 2
    svc = RetrievalService.from_state(state, rg_executable=a.rg, limits=RetrievalLimits())
    req = SearchRequest(
        patterns=a.patterns, mode="regex" if a.regex else "literal", case=a.case or "sensitive",
        filters=FileFilter(paths=a.paths, directories=a.directories, include=a.include, exclude=a.exclude,
                           project_root=a.project_root, languages=a.languages, extensions=a.extensions,
                           categories=a.categories),
        max_returned_matches=a.max_matches, timeout_seconds=a.timeout)
    res = svc.retrieve(req, context_lines=a.context, max_excerpts=a.max_excerpts)
    out = {"search": res.search, "excerpts": res.excerpts} if a.full else res.compact
    json.dump(to_jsonable(out), sys.stdout, indent=2, default=str)
    print()
    return {"ok": 0, "no_match": 1, "empty_scope": 1, "incomplete": 3}.get(res.search.status, 2)


if __name__ == "__main__":
    sys.exit(main())
