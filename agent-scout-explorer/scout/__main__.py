"""CLI: python -m scout <repo> "<objective>" [--full] [--max-files N] [--timeout S] [--exclude PAT ...]"""
from __future__ import annotations

import argparse
import json
import sys

from .graph import run_phase1
from .schemas import Limits


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scout", description="Phase 1 repository discovery (read-only).")
    ap.add_argument("repo")
    ap.add_argument("objective")
    ap.add_argument("--full", action="store_true", help="emit the internal context instead of the compact one")
    ap.add_argument("--max-files", type=int, default=Limits.max_files)
    ap.add_argument("--timeout", type=float, default=Limits.timeout_seconds)
    ap.add_argument("--exclude", action="append", default=[], help="gitignore-style pattern; repeatable")
    a = ap.parse_args(argv)
    state = run_phase1(a.repo, a.objective, Limits(max_files=a.max_files, timeout_seconds=a.timeout,
                                                   extra_excludes=a.exclude))
    ctx = state["context"]["internal" if a.full else "compact"]
    json.dump(ctx, sys.stdout, indent=2, default=str)
    print()
    return 0 if state["mission"].valid else 2


if __name__ == "__main__":
    sys.exit(main())
