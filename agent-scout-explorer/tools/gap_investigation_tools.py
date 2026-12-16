"""Tools of the gap investigator: the existing capabilities, as functions a model can call.

Every tool runs real repository analysis (code_search, code_parsing, metadata_storage, codebase_memory) and
records what it saw as numbered observations (O1, O2, ...) with exact path, lines and symbol. The model can
only cite observation ids; evidence is then built from the files at those locations and validated like all
other evidence, so a location the tools did not observe can never enter the report.

Each call is keyed by tool + arguments; a repeated call is not executed again (the earlier result is
pointed to instead). The number of calls is bounded by the investigator (ToolCallLimitMiddleware).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from langchain_core.tools import StructuredTool

from code_parsing import detect_language, parse_file
from code_search import search as text_search
from codebase_memory import CodebaseMemory
from metadata_storage import MetadataStore, default_db_path
from nodes.common import called_names, enclosing, extract_structure, imported_names, is_test_path, read_lines
from state import SymbolDef

MAX_READ_LINES = 150       # one read_source call
DEF_PREVIEW_LINES = 80     # body shown by find_definition
MAX_FILES_PER_LOOKUP = 12  # files parsed to find a definition


@dataclass
class Observation:
    id: str
    kind: str                  # definition | code | reference | relationship
    path: str
    start_line: int
    end_line: int
    symbol: Optional[str]
    claim: str
    sources: list[str]         # capabilities that produced it


@dataclass
class GapTools:
    root: str
    known_definitions: list[SymbolDef] = field(default_factory=list)  # from the structural engine
    memory_project: Optional[str] = None
    done_calls: dict[str, str] = field(default_factory=dict)          # key -> short result (earlier rounds too)
    first_observation: int = 0
    observations: dict[str, Observation] = field(default_factory=dict)
    steps: list[str] = field(default_factory=list)
    executed: int = 0
    _defs: dict[str, list[SymbolDef]] = field(default_factory=dict)

    # ---------- helpers ----------
    def _observe(self, kind, path, start, end, symbol, claim, sources=("code_parsing",)) -> str:
        oid = f"O{self.first_observation + len(self.observations) + 1}"
        self.observations[oid] = Observation(oid, kind, path, start, end, symbol, claim, list(sources))
        return oid

    def _safe(self, path: str) -> str:
        """Repository-relative path, refusing anything outside the repository."""
        root = Path(self.root).resolve()
        p = (root / path.replace("\\", "/").lstrip("/")).resolve()
        if root != p and root not in p.parents:
            raise ValueError(f"path outside the repository: {path}")
        if not p.is_file():
            raise ValueError(f"no such file: {path}")
        return p.relative_to(root).as_posix()

    def _definitions(self, rel: str) -> list[SymbolDef]:
        if rel not in self._defs:
            known = [d for d in self.known_definitions if d.path == rel]
            if known:
                self._defs[rel] = known
            elif detect_language(rel) is None:
                self._defs[rel] = []
            else:
                try:
                    self._defs[rel] = extract_structure(parse_file(Path(self.root) / rel), rel)[0]
                except Exception:  # noqa: BLE001 - an unparsable file has no definitions for us
                    self._defs[rel] = []
        return self._defs[rel]

    def _numbered(self, rel: str, start: int, end: int) -> str:
        lines = read_lines(self.root, rel)
        return "\n".join(f"{i:>5}  {lines[i - 1]}" for i in range(start, min(end, len(lines)) + 1))

    def _locate(self, name: str, path_hint: Optional[str] = None) -> list[SymbolDef]:
        """Definitions of name (or Container.name), from known definitions, else files that mention it."""
        short = name.rpartition(".")[2]
        container = name.rpartition(".")[0].split(".")[-1] or None

        def match(d: SymbolDef) -> bool:
            return d.name == short and (container is None or (d.container or "").endswith(container))

        found = [d for d in self.known_definitions if match(d)]
        if not found:
            res = text_search(self.root, short, literal=True, word=True, case="sensitive", max_results=400,
                              max_per_file=1)
            files = list(dict.fromkeys(m.path for m in res.matches))
            files.sort(key=lambda f: (is_test_path(f), -_shared(f, path_hint)))
            for f in files[:MAX_FILES_PER_LOOKUP]:
                found += [d for d in self._definitions(f) if match(d)]
                if found and not is_test_path(f):
                    break
        # real implementations near the hint first; one-line declarations (.d.ts stubs, signatures) last
        return sorted(found, key=lambda d: (is_test_path(d.path), d.start_line == d.end_line,
                                            -_shared(d.path, path_hint)))[:3]

    # ---------- tools ----------
    def find_definition(self, names: list[str], path_hint: Optional[str] = None) -> str:
        """Find where functions, methods, classes or types are defined, and show the start of their source.
        names: 1-5 identifiers (or Container.member) to look up in one call. path_hint: a file where they are
        probably defined."""
        if isinstance(names, str):
            names = [names]
        preview = DEF_PREVIEW_LINES if len(names) == 1 else max(25, DEF_PREVIEW_LINES // len(names))
        return "\n\n".join(self._definition(n, path_hint, preview) for n in names[:5])

    def _definition(self, name: str, path_hint: Optional[str], preview: int) -> str:
        defs = self._locate(name, path_hint)
        if not defs:
            return f"No definition named {name} found in the repository (searched files that mention it)."
        out = []
        for d in defs[:2]:
            qual = f"{d.container}.{d.name}" if d.container else d.name
            oid = self._observe("definition", d.path, d.start_line, d.end_line, qual,
                                f"{d.kind} {qual} is defined in {d.path}:{d.start_line}-{d.end_line}")
            shown = min(d.end_line, d.start_line + preview - 1)
            more = (f"\n... body continues to line {d.end_line}: read_source('{d.path}', {shown + 1}, {d.end_line})"
                    if shown < d.end_line else "")
            out.append(f"[{oid}] {d.kind} {qual} at {d.path}:{d.start_line}-{d.end_line}\n"
                       f"{self._numbered(d.path, d.start_line, shown)}{more}")
        return "\n\n".join(out)

    def read_source(self, path: str, start_line: int, end_line: int) -> str:
        """Read lines start_line..end_line (inclusive, at most 150) of a repository file, with line numbers."""
        rel = self._safe(path)
        total = len(read_lines(self.root, rel))
        start = max(1, int(start_line))
        end = min(total, int(end_line), start + MAX_READ_LINES - 1)
        if start > end:
            return f"{rel} has {total} lines; nothing at {start_line}-{end_line}."
        enc = enclosing(self._definitions(rel), rel, start)
        symbol = (f"{enc.container}.{enc.name}" if enc and enc.container else enc.name) if enc else None
        oid = self._observe("code", rel, start, end, symbol,
                            f"source of {symbol} at {rel}:{start}-{end}" if symbol else f"source {rel}:{start}-{end}",
                            ("code_parsing",))
        return f"[{oid}] {rel}:{start}-{end} (file has {total} lines)\n{self._numbered(rel, start, end)}"

    def find_callers(self, name: str) -> str:
        """Find the functions that call name (call sites with their enclosing function)."""
        short = name.rpartition(".")[2]
        res = text_search(self.root, short, literal=True, word=True, case="sensitive", max_results=300,
                          max_per_file=10)
        out = []
        for m in sorted(res.matches, key=lambda m: is_test_path(m.path)):  # production callers first
            rest = m.text[m.text.find(short) + len(short):].lstrip() if short in m.text else ""
            if not rest.startswith(("(", "<")) or detect_language(m.path) is None:
                continue  # not a call in code (docs mention calls too)
            enc = enclosing(self._definitions(m.path), m.path, m.line)
            if enc and enc.name == short and enc.start_line == m.line:
                continue  # the definition itself
            caller = (f"{enc.container}.{enc.name}" if enc and enc.container else enc.name) if enc else m.path
            start, end = (enc.start_line, enc.end_line) if enc and enc.end_line - enc.start_line < 60 \
                else (max(1, m.line - 3), m.line + 3)
            oid = self._observe("reference", m.path, start, end, short, f"{caller} calls {short} at {m.path}:{m.line}",
                                ("code_search", "code_parsing"))
            out.append(f"[{oid}] {caller} calls {short} at {m.path}:{m.line}: {m.text.strip()[:140]}")
            if len(out) >= 15:
                break
        return "\n".join(out) if out else f"No call sites of {short} found."

    def find_callees(self, name: str, path_hint: Optional[str] = None) -> str:
        """List what a function calls, and where each callee is defined when it is code of this repository."""
        defs = self._locate(name, path_hint)
        if not defs:
            return f"No definition named {name} found, so its callees are unknown."
        d = defs[0]
        lines = read_lines(self.root, d.path)
        body = "\n".join(lines[d.start_line - 1:d.end_line])
        imports = imported_names(lines)
        out = [f"{d.name} ({d.path}:{d.start_line}-{d.end_line}) calls:"]
        external = []
        for callee in called_names(body):
            if callee == d.name:
                continue
            target = next((x for x in self._definitions(d.path) if x.name == callee), None) or \
                next((x for x in self.known_definitions if x.name == callee), None)
            line = next((d.start_line + i for i, l in enumerate(lines[d.start_line - 1:d.end_line])
                         if f"{callee}(" in l.replace(" (", "(")), d.start_line)
            if target:
                oid = self._observe("relationship", d.path, line, line, callee, f"{d.name} calls {callee} at {d.path}:{line}")
                out.append(f"[{oid}] {callee} (line {line}) -> defined at {target.path}:{target.start_line}-{target.end_line}")
            elif callee in imports:
                oid = self._observe("relationship", d.path, line, line, callee, f"{d.name} calls {callee} at {d.path}:{line}")
                out.append(f"[{oid}] {callee} (line {line}) -> imported; use find_definition('{callee}')")
            else:
                external.append(callee)
        if external:
            out.append(f"not defined in the parsed code (builtins, libraries or methods): {', '.join(external[:25])}")
        return "\n".join(out)

    def search_code(self, pattern: str, literal: bool = True, path_glob: Optional[str] = None) -> str:
        """Search the repository text (ripgrep). literal=False makes pattern a regex. path_glob narrows files."""
        res = text_search(self.root, pattern, literal=literal, globs=[path_glob] if path_glob else None,
                          max_results=20, max_per_file=3)
        out = []
        for m in res.matches:
            oid = self._observe("code", m.path, max(1, m.line - 2), m.line + 2, None, f"'{pattern}' occurs at {m.path}:{m.line}",
                                ("code_search",))
            out.append(f"[{oid}] {m.path}:{m.line}: {m.text.strip()[:160]}")
        return "\n".join(out) if out else f"No matches for {pattern!r}."

    def graph_neighbours(self, name: str) -> str:
        """Relationships of a symbol from the persisted knowledge graph (calls, imports, inheritance), else
        from the codebase-memory call graph."""
        out = []
        db = default_db_path(self.root)
        if db.exists():
            store = MetadataStore(self.root)
            try:
                rows = store.relations(name, direction="out", limit=25) + store.relations(name, direction="in", limit=25)
            finally:
                store.close()
            for r in rows:
                line = f"{r['src']} --{r['kind']}--> {r['dst']}" + (f" (defined {r['dst_file']}:{r['dst_line']})" if r["dst_file"] else "")
                if r["path"] and r["line"]:
                    oid = self._observe("relationship", r["path"], r["line"], r["line"], name,
                                        f"{r['src']} {r['kind']} {r['dst']} at {r['path']}:{r['line']}",
                                        ("knowledge_graph", "metadata_storage"))
                    line = f"[{oid}] {line} at {r['path']}:{r['line']}"
                out.append(line)
        if not out and self.memory_project:
            with CodebaseMemory() as mem:
                tr = mem.trace(self.memory_project, name.rpartition(".")[2], direction="both", depth=1)
            for key in ("callers", "callees"):
                block = tr.get(key) or {}
                for row in (block.get("rows", []) if isinstance(block, dict) else block)[:15]:
                    qn = row.get("qn") or ""
                    if qn.startswith(self.memory_project + "."):
                        out.append(f"{key[:-1]}: {qn.removeprefix(self.memory_project + '.')} "
                                   "(no location: use find_definition to get one)")
        return "\n".join(out) if out else f"No graph relationships known for {name}."

    # ---------- model-facing tools ----------
    def as_tools(self) -> list[StructuredTool]:
        def wrap(fn):
            def run(**kwargs):
                key = f"{fn.__name__}({json.dumps(kwargs, sort_keys=True)})"
                if key in self.done_calls:
                    return f"Already called {key}; result was: {self.done_calls[key]}. Choose a different action."
                self.executed += 1
                try:
                    result = fn(**kwargs)
                except Exception as e:  # noqa: BLE001 - the model observes the failure and adapts
                    result = f"Tool error: {type(e).__name__}: {str(e)[:200]}"
                first = result.splitlines()[0][:160] if result else ""
                self.done_calls[key] = first
                self.steps.append(f"{key} -> {first}")
                return result
            return StructuredTool.from_function(func=_signature(fn, run), name=fn.__name__, description=fn.__doc__)
        return [wrap(f) for f in (self.find_definition, self.read_source, self.find_callers, self.find_callees,
                                  self.search_code, self.graph_neighbours)]


def _shared(path: str, hint: Optional[str]) -> int:
    """Number of leading path components path shares with hint."""
    if not hint:
        return 0
    n = 0
    for a, b in zip(path.split("/"), hint.split("/")):
        if a != b:
            break
        n += 1
    return n


def _signature(fn, run):
    """run(**kwargs) with fn's signature and annotations, so the tool schema matches fn."""
    import functools
    import inspect

    @functools.wraps(fn)
    def call(*args, **kwargs):
        bound = inspect.signature(fn).bind(*args, **kwargs)
        bound.apply_defaults()
        return run(**bound.arguments)
    return call
