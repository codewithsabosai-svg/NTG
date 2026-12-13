"""Per-function syntactic metrics for performance investigation. Pure: bytes in, data out.

Loop and branch nodes are recognized by the words in their kind (conventions.py), so every grammar is
handled the same way. These are structural signals (nesting, repeated calls), not measurements.
"""
from __future__ import annotations

import bisect
import re

from .conventions import BRANCH_WORDS, IO_WORDS, LOOP_WORDS, callee, final_name, is_call_kind, text, words
from .extract import parse

_SPLIT = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")


def _is_loop(kind: str) -> bool:
    w = words(kind)
    return bool(w & LOOP_WORDS) and not w & {"keyword", "label", "variable", "body", "range"}


def _name_words(name: str) -> set[str]:
    return {p.lower() for p in _SPLIT.findall(name)}


def function_metrics(data: bytes, loaded, symbols, limits) -> list[dict]:
    """For each function/method symbol: lines, max loop depth, branches, calls inside loops (I/O-like flagged)."""
    funcs = sorted((s for s in symbols if s.kind in ("function", "method")), key=lambda s: s.location.start_byte)
    if not funcs:
        return []
    tree = parse(data, loaded, limits)
    if tree is None:
        return []
    starts = [f.location.start_byte for f in funcs]
    stats = {f.symbol_id: {"symbol": f, "max_loop_depth": 0, "branches": 0, "loop_calls": {}, "io_loop_calls": set()}
             for f in funcs}

    def owner(b: int):
        j = bisect.bisect_right(starts, b) - 1
        while j >= 0:   # nearest preceding function that still contains b (functions nest)
            f = funcs[j]
            if f.location.start_byte <= b < f.location.end_byte:
                return stats[f.symbol_id]
            j -= 1
        return None

    stack = [(tree.root_node, 0)]
    visited = 0
    while stack and visited < 500_000:  # shortcut: lambdas inside a loop inherit its depth; fine as a signal   # bounded walk; huge generated files are cut off, not hung on
        n, depth = stack.pop()
        visited += 1
        if not n.is_named:
            continue
        here = depth
        if _is_loop(n.type):
            here = depth + 1
            st = owner(n.start_byte)
            if st:
                st["max_loop_depth"] = max(st["max_loop_depth"], here)
        elif words(n.type) & BRANCH_WORDS and not words(n.type) & {"keyword"}:
            st = owner(n.start_byte)
            if st:
                st["branches"] += 1
        if depth and is_call_kind(n.type):
            target = final_name(callee(n))
            st = owner(n.start_byte)
            if target is not None and st:
                name = text(target)[:80]
                st["loop_calls"][name] = st["loop_calls"].get(name, 0) + 1
                if _name_words(name) & IO_WORDS:
                    st["io_loop_calls"].add(name)
        stack.extend((c, here) for c in reversed(n.children))
    out = []
    for st in stats.values():
        f = st["symbol"]
        out.append({"symbol": f, "lines": f.location.end_line - f.location.start_line + 1,
                    "max_loop_depth": st["max_loop_depth"], "branches": st["branches"],
                    "loop_calls": dict(sorted(st["loop_calls"].items(), key=lambda kv: -kv[1])[:8]),
                    "io_loop_calls": sorted(st["io_loop_calls"])})
    return out
