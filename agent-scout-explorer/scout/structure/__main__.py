"""Phase 3 CLI: python -m scout.structure <repo> [--symbol NAME] [--refs NAME] [--deps PATH] [--outline PATH] [--cache FILE]"""
from __future__ import annotations

import argparse
import json
import sys

from ..context import to_jsonable
from ..graph import run_phase1
from .index import CodeIndex


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scout.structure", description="Read-only code structure index.")
    ap.add_argument("repo")
    ap.add_argument("--symbol", help="look up definitions by name or Qualified.name")
    ap.add_argument("--kind", action="append", help="restrict --symbol to kinds (class, function, method, ...)")
    ap.add_argument("--refs", help="find references to an identifier (needs ripgrep)")
    ap.add_argument("--deps", help="dependencies and dependents of a repo-relative file")
    ap.add_argument("--outline", help="symbols defined in a repo-relative file")
    ap.add_argument("--graph", action="store_true", help="internal file dependency graph")
    ap.add_argument("--cache", help="index cache file OUTSIDE the repository (enables incremental reuse across runs)")
    ap.add_argument("--rg", default=None, help="path to ripgrep for --refs")
    a = ap.parse_args(argv)

    state = run_phase1(a.repo, "structure index")
    if not state["mission"].valid or state.get("inventory") is None:
        json.dump({"errors": state.get("errors", [])}, sys.stdout, indent=2)
        print()
        return 2
    idx = CodeIndex.from_state(state, cache_path=a.cache)
    idx.build()
    out: dict = {}
    if a.symbol:
        out["symbols"] = idx.find_symbols(a.symbol, kind=a.kind)
    if a.refs:
        from ..retrieval import RetrievalService
        defs = idx.find_symbols(a.refs)
        sid = defs[0].symbol_id if len(defs) == 1 else None  # unique definition: enables import-linked confidence
        out["references"] = idx.find_references(None if sid else a.refs, symbol_id=sid,
                                                retrieval=RetrievalService.from_state(state, rg_executable=a.rg))
    if a.deps:
        out["dependencies"], out["dependents"] = idx.dependencies(a.deps), idx.dependents(a.deps)
    if a.outline:
        out["outline"] = [f"{s.location.start_line}-{s.location.end_line} {s.kind} {s.qualified_name}"
                          for s in idx.outline(a.outline)]
    if a.graph:
        out["graph"] = idx.dependency_graph()
    if not out:
        out = idx.compact()
    else:
        out["stats"] = idx.stats
    if idx.warnings:
        out["warnings"] = idx.warnings
    json.dump(to_jsonable(out), sys.stdout, indent=2, default=str)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
