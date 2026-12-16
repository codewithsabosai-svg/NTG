"""Helpers shared by the nodes: guarded capability calls, file access, and syntax-tree definitions."""
from __future__ import annotations

import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from state import Relationship, SymbolDef


class NodeRun:
    """Collects what one node execution did: capabilities used, warnings, timing. A capability that fails
    (missing binary, timeout, bad input) becomes a warning and None, so the node continues with the rest."""

    def __init__(self, node: str):
        self.node, self.t0 = node, time.perf_counter()
        self.warnings: list[str] = []
        self.used: list[str] = []

    def call(self, capability: str, fn: Callable[..., Any], *args, **kwargs) -> Any:
        try:
            out = fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - a tool failure must not stop exploration
            self.warnings.append(f"{self.node}: {capability} failed: {type(e).__name__}: {str(e)[:300]}")
            return None
        if capability not in self.used:
            self.used.append(capability)
        return out

    def warn(self, message: str) -> None:
        self.warnings.append(f"{self.node}: {message}")

    def update(self, note: str = "", **fields) -> dict:
        took = time.perf_counter() - self.t0
        return fields | {"warnings": self.warnings, "capabilities_used": [f"{self.node}:{c}" for c in self.used],
                         "history": [f"{self.node} ({took:.1f}s){': ' + note if note else ''}"]}


@lru_cache(maxsize=512)
def _read(path: str, mtime: float) -> tuple[str, ...]:
    return tuple(Path(path).read_text(encoding="utf-8", errors="replace").splitlines())


def read_lines(root: str, rel: str) -> list[str]:
    p = Path(root) / rel
    try:
        return list(_read(str(p), p.stat().st_mtime))
    except OSError:
        return []


# shortcut: long definitions are cut at max_lines, so the report can miss a long body's tail; split by inner
# blocks if downstream agents need whole long functions.
def excerpt(root: str, rel: str, start: int, end: int, max_lines: int = 60) -> str:
    lines = read_lines(root, rel)
    end = min(end, start + max_lines - 1, len(lines))
    return "\n".join(lines[start - 1:end])


def in_scope(path: str, scope: list[str]) -> bool:
    return not scope or any(path == s.strip("/") or path.startswith(s.strip("/") + "/") for s in scope)


# ---------- languages ----------
def lsp_language(parser_language: str | None) -> str | None:
    """symbol_intelligence server key for a code_parsing language name (tsx is served by the TS server)."""
    return {"tsx": "typescript"}.get(parser_language or "", parser_language)


# ---------- definitions from syntax trees (language-agnostic: grammar node-type vocabulary) ----------
_DEF_WORD = re.compile(r"(?:^|_)(class|struct|interface|trait|enum|union|protocol|record|module|namespace|impl|"
                       r"function|method|constructor|type_alias|type_spec)(?:_|$)")
_DEF_SUFFIX = ("_definition", "_declaration", "_item", "_spec", "_signature")
_IMPORT = re.compile(r"^(import|import_from|use|preproc_include|include|using|require|package_import)"
                     r"(_statement|_declaration|_directive|_clause)?$|^import_")
_CONTAINERS = ("class", "struct", "interface", "trait", "impl", "module", "namespace", "protocol", "record", "enum")


def _kind(node_type: str, in_container: bool) -> str:
    word = _DEF_WORD.search(node_type).group(1)
    if word in ("function", "method", "constructor") and (in_container or word != "function"):
        return "method"
    return {"type_alias": "type", "type_spec": "type", "impl": "impl"}.get(word, word)


def _name(node) -> str | None:
    for field in ("name", "type", "declarator"):
        n = node.child_by_field_name(field)
        while n is not None and n.child_by_field_name("declarator") is not None:  # C: pointer/function declarators
            n = n.child_by_field_name("declarator")
        if n is not None and n.text and len(n.text) < 120 and b"\n" not in n.text:
            return n.text.decode("utf-8", "replace")
    for c in node.named_children:
        if "identifier" in c.type and c.text:
            return c.text.decode("utf-8", "replace")
    return None


def extract_structure(parsed, rel: str) -> tuple[list[SymbolDef], list[Relationship]]:
    """Definitions (classes, functions, methods, interfaces, ...) and imports of one parsed file, found by
    the grammar's node-type names (`*_definition`, `*_declaration`, `*_item`, ...), so no language is
    special-cased. Functions assigned to variables (const f = () => ...) count as functions."""
    defs: list[SymbolDef] = []
    imports: list[Relationship] = []
    stack = [(parsed.root, None, False)]  # node, container name, inside a class-like container
    while stack:
        node, container, in_cls = stack.pop()
        t = node.type
        name, kind = None, None
        if _DEF_WORD.search(t) and t.endswith(_DEF_SUFFIX):
            name, kind = _name(node), _kind(t, in_cls)
        elif t == "variable_declarator" or t.endswith("_declarator") and node.child_by_field_name("value") is not None:
            value = node.child_by_field_name("value")
            if value is not None and ("function" in value.type or "arrow" in value.type or "lambda" in value.type):
                name, kind = _name(node), "function"
        elif _IMPORT.search(t):
            text = node.text.decode("utf-8", "replace").strip().splitlines()[0][:200] if node.text else ""
            if text:
                imports.append(Relationship(src=rel, dst=text, kind="imports", path=rel,
                                            line=node.start_point[0] + 1, source="code_parsing"))
            continue
        if name and kind:
            defs.append(SymbolDef(name=name, kind=kind, path=rel, start_line=node.start_point[0] + 1,
                                  end_line=node.end_point[0] + 1, container=container, source="code_parsing"))
            if kind in _CONTAINERS:
                container, in_cls = name, True
            elif kind in ("function", "method"):
                container, in_cls = name, False
        stack += [(c, container, in_cls) for c in reversed(node.named_children)]
    return defs, imports


def enclosing(defs: list[SymbolDef], path: str, line: int) -> SymbolDef | None:
    """Innermost definition of path that contains line."""
    hits = [d for d in defs if d.path == path and d.start_line <= line <= d.end_line]
    return min(hits, key=lambda d: d.end_line - d.start_line) if hits else None


def terms_score(text: str, terms: list[str]) -> float:
    """Share of terms that occur in text (case-insensitive)."""
    if not terms:
        return 0.0
    low = text.lower()
    return sum(1 for t in terms if t and t.lower() in low) / len(terms)


# shortcut: calls are found by the `name(` shape, not per-language call nodes; method calls via `.name(` are
# included. Callers filter the names by repository definitions/imports, which removes keywords and builtins.
_CALL = re.compile(r"(?<![\w$])([A-Za-z_$][\w$]*)\s*(?:<[^<>()\n]{0,80}>)?\s*\(")


def called_names(text: str) -> list[str]:
    """Names called in a piece of code, in order of first call."""
    return list(dict.fromkeys(m.group(1) for m in _CALL.finditer(text or "")))


def is_test_path(path: str) -> bool:
    parts = path.lower().split("/")
    name = parts[-1]
    return (any(p in ("test", "tests", "__tests__", "spec", "specs") for p in parts[:-1])
            or name.startswith("test_") or ".test." in name or ".spec." in name or name.endswith("_test.go"))


_IMPORT_LINE = re.compile(r"^\s*(?:import|from|export\s+\{|export\s+\*|use|using|#include|require|"
                          r"(?:const|let|var)\s+.*\brequire\s*\()|\bimport\s*\(")


def imported_names(lines: list[str]) -> set[str]:
    """Identifiers appearing in a file's import statements (any language using import/from/use/include/
    require): a call to one of them is code from another file of the repository or a library."""
    out: set[str] = set()
    for line in lines[:300]:
        if _IMPORT_LINE.search(line):
            out |= set(re.findall(r"[A-Za-z_$][\w$]*", line))
    return out
