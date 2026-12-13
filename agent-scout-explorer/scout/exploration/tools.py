"""Typed tool registry over the existing services. Tools never widen the mission scope and never write.

The registry describes itself (name, description, JSON schema, availability) to the model; nothing maps
missions to tools. Every handler returns a bounded, redacted ToolOutcome plus normalized evidence.
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..retrieval import ExcerptRequest, FileFilter, RetrievalLimits, RetrievalService, SearchRequest
from ..retrieval.filters import normalize_rel
from ..schemas import ScoutState
from .schemas import EvidenceItem, ExplorationBudget, ScopeSpec, ToolOutcome

# ---------- secret redaction (defense in depth: sensitive files are already never inventoried) ----------
_SECRET_PATTERNS = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)", re.S),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\b(?:sk|rk|pk)-(?:live-|test-|proj-)?[A-Za-z0-9_\-]{20,}\b"),
    re.compile(r"\bxox[abpors]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
]
_ASSIGNMENT = re.compile(
    r"""(?i)\b([\w.-]*(?:api[_-]?key|secret|token|passw(?:or)?d|pwd|credential|auth[_-]?key|private[_-]?key)[\w.-]*)
        (\s*[:=]\s*|\s*=>\s*)(['"]?)([^\s'",;]{6,})(\3)""", re.X)


def redact(text: str) -> tuple[str, bool]:
    out = text
    for p in _SECRET_PATTERNS:
        out = p.sub("[REDACTED]", out)
    out = _ASSIGNMENT.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}[REDACTED]{m.group(5)}", out)
    return out, out != text


def _eid(*parts: Any) -> str:
    return "e" + hashlib.sha1("\x1f".join(map(str, parts)).encode()).hexdigest()[:10]


# ---------- argument models ----------
class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ListFilesArgs(_Args):
    directories: list[str] = Field(default_factory=list, max_length=10)
    languages: list[str] = Field(default_factory=list, max_length=10)
    extensions: list[str] = Field(default_factory=list, max_length=10)
    include: list[str] = Field(default_factory=list, max_length=10, description="gitignore-style patterns")
    limit: int = Field(default=50, ge=1, le=200)


class SearchArgs(_Args):
    patterns: list[str] = Field(min_length=1, max_length=5)
    mode: Literal["literal", "regex"] = "literal"
    case: Literal["sensitive", "insensitive", "smart"] = "smart"
    directories: list[str] = Field(default_factory=list, max_length=10)
    languages: list[str] = Field(default_factory=list, max_length=10)
    include: list[str] = Field(default_factory=list, max_length=10)
    max_matches: int = Field(default=30, ge=1, le=100)


class SearchAndReadArgs(SearchArgs):
    max_excerpts: int = Field(default=4, ge=1, le=8)
    context_lines: int = Field(default=6, ge=0, le=30)


class ReadExcerptArgs(_Args):
    path: str | None = None
    match_id: str | None = Field(default=None, description="from search_text results; centres the excerpt")
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    context_lines: int = Field(default=6, ge=0, le=30)

    @model_validator(mode="after")
    def _target(self):
        if not self.path and not self.match_id:
            raise ValueError("give path (optionally with start_line/end_line) or match_id")
        if self.start_line and self.end_line and self.end_line < self.start_line:
            raise ValueError("end_line < start_line")
        return self


class FindSymbolsArgs(_Args):
    name: str = Field(min_length=1, max_length=200, description="name, or Qualified.name with a dot")
    kind: str | None = Field(default=None, description="class | function | method | interface | struct | ...")
    match: Literal["exact", "prefix", "contains"] = "exact"
    case_sensitive: bool = False
    path: str | None = Field(default=None, description="file or directory prefix")
    limit: int = Field(default=20, ge=1, le=100)


class PathArgs(_Args):
    path: str


class SymbolArgs(_Args):
    symbol_id: str = Field(description="the symbol_id=... value from find_symbols / file_outline (not an evidence id)")


class ReferencesArgs(_Args):
    symbol_id: str | None = None
    name: str | None = Field(default=None, description="identifier, when no symbol_id is known")
    limit: int = Field(default=30, ge=1, le=100)

    @model_validator(mode="after")
    def _target(self):
        if not self.symbol_id and not self.name:
            raise ValueError("give symbol_id or name")
        return self


class ToolError(Exception):
    """Expected, model-facing failure (invalid scope, unknown id, ...)."""


# ---------- per-mission session: one inventory, one retrieval service, one lazy index ----------
class Session:
    def __init__(self, state: ScoutState, budget: ExplorationBudget, deadline: float,
                 retrieval: RetrievalService | None = None, retrieval_limits: RetrievalLimits | None = None,
                 index_factory: Callable[..., Any] | None = None):
        self.state, self.budget, self.deadline = state, budget, deadline
        self.retrieval = retrieval or RetrievalService.from_state(state, limits=retrieval_limits)
        self.inventory = state["inventory"]
        self._index_factory = index_factory
        self._index = None
        self._index_stale = False
        self.index_error: str | None = None
        self.index_seconds = 0.0
        self.index_limitations: list[str] = []
        self.scope = ScopeSpec()
        self.scope_files: set[str] | None = None   # None = whole inventory
        self.seen_matches: dict[str, Any] = {}

    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    def refresh(self, state: ScoutState) -> None:
        """New Phase 1 state (files changed): new search service; the index updates incrementally on next use."""
        self.state, self.inventory = state, state["inventory"]
        self.retrieval = RetrievalService.from_state(state, limits=self.retrieval.limits)
        self.seen_matches = {}
        self.scope, self.scope_files = ScopeSpec(), None
        self._index_stale = self._index is not None

    # ---------- scope ----------
    def set_scope(self, spec: ScopeSpec) -> tuple[bool, str]:
        """Validate and apply. Invalid or empty scopes are refused (the previous scope stays)."""
        if spec.is_empty():
            self.scope, self.scope_files, self._index_stale = spec, None, self._index is not None
            return True, "whole repository"
        try:
            dirs = [normalize_rel(d) for d in spec.directories]
        except ValueError as e:
            return False, str(e)
        res = self.retrieval.filter_files(FileFilter(directories=dirs, languages=spec.languages,
                                                     include=spec.include, exclude=spec.exclude))
        if res.errors:
            return False, "; ".join(res.errors)[:300]
        if not res.files:
            return False, "scope matches no inventoried files"
        self.scope = spec.model_copy(update={"directories": dirs})
        self.scope_files = {f.path for f in res.files}
        self._index_stale = self._index is not None
        return True, f"{len(self.scope_files)} files"

    def in_scope(self, path: str) -> bool:
        return self.scope_files is None or path in self.scope_files

    def in_scope_dir(self, path: str) -> bool:
        """For paths the inventory skipped (so never in scope_files): inside the scope's directories."""
        return self.scope_files is None or not self.scope.directories or any(
            d in (".", "") or path == d or path.startswith(d.rstrip("/") + "/") for d in self.scope.directories)

    def scoped_filter(self, directories=(), languages=(), include=(), extensions=()) -> FileFilter:
        """Tool-level filter intersected with the mission scope; never wider than the scope."""
        try:
            dirs = [normalize_rel(d) for d in directories]
        except ValueError as e:
            raise ToolError(str(e)) from None
        flt = FileFilter(directories=dirs, languages=list(languages), include=list(include),
                         extensions=list(extensions))
        if self.scope_files is None:
            return flt
        res = self.retrieval.filter_files(flt)
        if res.errors:
            raise ToolError("; ".join(res.errors)[:300])
        paths = sorted(f.path for f in res.files if f.path in self.scope_files)
        if not paths:
            raise ToolError("filters select no files inside the mission scope")
        return FileFilter(paths=paths)

    def check_path(self, path: str) -> str:
        try:
            p = normalize_rel(path)
        except ValueError as e:
            raise ToolError(str(e)) from None
        if not self.in_scope(p):
            raise ToolError(f"{p} is outside the mission scope or not inventoried")
        return p

    def retrieval_budget(self):
        b = self.retrieval.new_budget()
        b.deadline = min(b.deadline, self.deadline)   # the mission deadline bounds every search
        return b

    # ---------- capabilities ----------
    def search_available(self) -> tuple[bool, str]:
        caps = self.retrieval.engine.capabilities()
        return (True, "") if caps.get("available", True) else (False, caps.get("reason", "search unavailable"))

    def structure_available(self) -> tuple[bool, str]:
        if self.index_error:
            return False, self.index_error
        if self._index is None and self.index_seconds >= self.budget.index_timeout_seconds:
            return False, "structural indexing budget exhausted"
        try:
            import tree_sitter  # noqa: F401
        except ImportError:
            return False, "tree-sitter not installed (pip install .[structure])"
        return True, ""

    def index(self):
        """Lazily build (or incrementally update) the structural index over the mission scope."""
        if self._index is not None and not self._index_stale:
            return self._index
        ok, why = self.structure_available()
        if not ok:
            raise ToolError(why)
        allowed = self.budget.index_timeout_seconds - self.index_seconds
        timeout = min(allowed, self.remaining())
        if timeout <= 1:
            raise ToolError("not enough time left for structural indexing")
        from ..structure import CodeIndex, StructureLimits
        inv = self.inventory if self.scope_files is None else replace(
            self.inventory, files=[f for f in self.inventory.files if f.path in self.scope_files])
        limits = StructureLimits(max_files=self.budget.index_max_files, timeout_seconds=timeout)
        t0 = time.monotonic()
        try:
            if self._index is None:
                factory = self._index_factory or CodeIndex
                self._index = factory(self.inventory.root, inv, self.state.get("languages"),
                                      self.state.get("manifests"), limits=limits)
            else:
                self._index.limits = limits
            stats = self._index.update({"inventory": inv, "languages": self.state.get("languages"),
                                        "manifests": self.state.get("manifests")})
        except Exception as e:  # a broken grammar install must not end the mission
            self.index_error = f"structural index failed: {type(e).__name__}: {e}"[:300]
            self._index = None
            raise ToolError(self.index_error) from None
        finally:
            self.index_seconds += time.monotonic() - t0
        self._index_stale = False
        if stats.truncated:
            self.index_limitations.append(f"structural index truncated ({stats.truncation_reason}): "
                                          f"{stats.files_considered} files considered")
        return self._index


# ---------- tool registry ----------
@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Session, Any, dict], ToolOutcome]
    needs: str = "none"                # none | search | structure | git

    def availability(self, s: Session) -> tuple[bool, str]:
        if self.needs == "git":
            from .analysis import git_available
            return git_available(s)
        if self.needs == "search":
            return s.search_available()
        if self.needs == "structure":
            return s.structure_available()
        return True, ""

    def definition(self, s: Session) -> dict[str, Any]:
        ok, why = self.availability(s)
        schema = self.args_model.model_json_schema()
        return {"name": self.name, "description": self.description, "available": ok,
                **({"unavailable_reason": why} if not ok else {}),
                "args": {k: _compact_schema(v) for k, v in schema.get("properties", {}).items()},
                "required": schema.get("required", [])}


def _compact_schema(p: dict) -> str:
    if "anyOf" in p:
        t = "|".join(x.get("type", "?") for x in p["anyOf"])
    elif "enum" in p:
        t = "|".join(map(str, p["enum"]))
    else:
        items = p.get("items", {})
        inner = "|".join(map(str, items["enum"])) if "enum" in items else items.get("type", "")
        t = p.get("type", "any") + (f"[{inner}]" if p.get("type") == "array" else "")
    d = f" = {p['default']!r}" if "default" in p and p["default"] not in ([], None) else ""
    return f"{t}{d}" + (f"  ({p['description']})" if p.get("description") else "")


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self.tools = {t.name: t for t in (tools if tools is not None else default_tools())}

    def definitions(self, s: Session) -> list[dict[str, Any]]:
        return [t.definition(s) for t in self.tools.values()]

    def any_available(self, s: Session) -> bool:
        return any(t.availability(s)[0] for t in self.tools.values())

    def validate(self, s: Session, name: str, args: dict) -> tuple[Tool | None, BaseModel | None, str]:
        tool = self.tools.get(name)
        if tool is None:
            return None, None, f"unknown tool {name!r}; available: {sorted(self.tools)}"
        ok, why = tool.availability(s)
        if not ok:
            return tool, None, f"tool {name} unavailable: {why}"
        try:
            return tool, tool.args_model.model_validate(args or {}), ""
        except Exception as e:
            return tool, None, f"invalid arguments for {name}: {str(e)[:400]}"


# ---------- evidence helpers ----------
def _ev(kind, path, start, end, content, verification, confidence, prov) -> EvidenceItem:
    text, red = redact(content)
    key = prov.get("match_id") or prov.get("symbol_id") or prov.get("key") or ""
    return EvidenceItem(_eid(kind, path, start, end, key), kind, path, start, end, text[:2_000],
                        verification, confidence, prov, red)


def _sym_line(sym) -> str:
    return f"{sym.kind} {sym.qualified_name} symbol_id={sym.symbol_id} {sym.path}:{sym.location.start_line}"


def _cap(items: list, n: int) -> tuple[list, int]:
    return items[:n], max(0, len(items) - n)


# ---------- handlers ----------
def _list_files(s: Session, a: ListFilesArgs, prov) -> ToolOutcome:
    flt = s.scoped_filter(a.directories, a.languages, a.include, a.extensions)
    res = s.retrieval.filter_files(flt)
    files = [f for f in res.files if s.in_scope(f.path)]
    shown, more = _cap(files, a.limit)
    return ToolOutcome("ok" if files else "empty",
                       {"files": [f"{f.path} ({f.language or f.category}, {f.size} B)" for f in shown],
                        "total": len(files), "omitted": more},
                       limitations=[] if res.inventory_complete else ["inventory truncated"])


def _search(s: Session, a: SearchArgs, prov, n_show: int):
    flt = s.scoped_filter(a.directories, a.languages, a.include)
    req = SearchRequest(list(a.patterns), mode=a.mode, case=a.case, filters=flt, max_returned_matches=a.max_matches)
    budget = s.retrieval_budget()
    res = s.retrieval.search(req, budget)
    if res.status == "failed":
        raise ToolError("; ".join(f"{e['code']}: {e['message']}" for e in res.errors)[:400] or "search failed")
    ev = []
    for m in res.matches:
        s.seen_matches[m.match_id] = m
        ev.append(_ev("text_match", m.path, m.line, m.line, m.preview, "matched", "heuristic",
                      {**prov, "match_id": m.match_id, "request_id": res.request_id}))
    c = res.coverage
    lim = [f"search {res.status}: {', '.join(c.truncation_reasons) or 'partial coverage'}"] \
        if res.status == "incomplete" else []
    summary = {"status": res.status, "request_id": res.request_id,
               "coverage": {"eligible": c.eligible_files, "searched": c.searched_files,
                            "not_searched": c.not_searched_files, "truncation": c.truncation_reasons},
               "matches": [f"[{e.evidence_id}] match_id={m.match_id} {m.path}:{m.line}: {e.content[:160]}"
                           for m, e in zip(res.matches[:n_show], ev)],
               "omitted": max(0, len(res.matches) - n_show)}
    return res, ev, summary, lim, budget


def _search_text(s: Session, a: SearchArgs, prov) -> ToolOutcome:
    res, ev, summary, lim, _ = _search(s, a, prov, s.budget.max_tool_result_items)
    status = {"ok": "ok", "no_match": "empty", "empty_scope": "empty"}.get(res.status, "partial")
    return ToolOutcome(status, summary, ev, limitations=lim)


def _excerpt_evidence(x, prov) -> EvidenceItem:
    conf = "verified" if x.verification == "verified" else x.verification
    return _ev("excerpt", x.path, x.start_line, x.end_line, x.text, x.verification, conf,
               {**prov, "excerpt_id": x.excerpt_id, "match_ids": x.match_ids, "key": x.excerpt_id})


def _excerpt_summary(ev: list[EvidenceItem], xs) -> list[dict]:
    return [{"evidence_id": e.evidence_id, "path": x.path, "lines": f"{x.start_line}-{x.end_line}",
             "verification": x.verification, "truncated": x.truncated,
             "text": "<<<untrusted repository content\n" + e.content[:1_500] + "\n>>>"} for e, x in zip(ev, xs)]


def _read_excerpt(s: Session, a: ReadExcerptArgs, prov) -> ToolOutcome:
    if a.match_id:
        m = s.retrieval.match(a.match_id)
        if m is None:
            raise ToolError(f"unknown match_id {a.match_id}: run search_text first")
        path = s.check_path(m.path)
        req = ExcerptRequest(path, match_id=a.match_id, context_lines=a.context_lines)
    else:
        path = s.check_path(a.path)
        start = a.start_line or 1
        end = a.end_line or start + s.retrieval.limits.max_lines_per_excerpt - 1
        req = ExcerptRequest(path, start_line=start, end_line=end)
    res = s.retrieval.read_excerpts([req], s.retrieval_budget())
    if not res.excerpts:
        f = res.failures[0] if res.failures else {"code": "failed", "message": ""}
        raise ToolError(f"{f['code']}: {f.get('message', '')}"[:300])
    ev = [_excerpt_evidence(x, prov) for x in res.excerpts]
    return ToolOutcome("ok", {"excerpts": _excerpt_summary(ev, res.excerpts)}, ev,
                       limitations=[f"excerpt truncated: {r}" for r in res.truncation_reasons])


def _search_and_read(s: Session, a: SearchAndReadArgs, prov) -> ToolOutcome:
    res, ev, summary, lim, budget = _search(s, a, prov, min(10, s.budget.max_tool_result_items))
    # one excerpt per file first, so a single noisy file cannot use the whole excerpt allowance
    picked, seen = [], set()
    for m in res.matches:
        if m.path not in seen and len(picked) < a.max_excerpts:
            picked.append(m)
            seen.add(m.path)
    xr = s.retrieval.read_excerpts([ExcerptRequest(m.path, match_id=m.match_id, context_lines=a.context_lines)
                                    for m in picked], budget) if picked else None
    xev = [_excerpt_evidence(x, prov) for x in xr.excerpts] if xr else []
    summary["excerpts"] = _excerpt_summary(xev, xr.excerpts) if xr else []
    status = "empty" if not res.matches else "ok" if res.status == "ok" else "partial"
    return ToolOutcome(status, summary, ev + xev, limitations=lim)


def _find_symbols(s: Session, a: FindSymbolsArgs, prov) -> ToolOutcome:
    idx = s.index()
    try:   # file or directory prefix; results are filtered to the scope below
        path = normalize_rel(a.path) if a.path else None
    except ValueError as e:
        raise ToolError(str(e)) from None
    path = None if path == "." else path
    syms = [x for x in idx.find_symbols(a.name, kind=a.kind, path=path, match=a.match,
                                        case_sensitive=a.case_sensitive) if s.in_scope(x.path)]
    shown, more = _cap(syms, a.limit)
    ev = [_ev("symbol", x.path, x.location.start_line, x.location.end_line, f"{x.kind} {x.qualified_name}: {x.signature}",
              "parsed", "syntactic", {**prov, "symbol_id": x.symbol_id}) for x in shown]
    return ToolOutcome("ok" if syms else "empty",
                       {"symbols": [f"[{e.evidence_id}] {_sym_line(x)} exported={x.exported}" for x, e in zip(shown, ev)],
                        "total": len(syms), "omitted": more}, ev, limitations=list(s.index_limitations))


def _file_outline(s: Session, a: PathArgs, prov) -> ToolOutcome:
    path = s.check_path(a.path)
    idx = s.index()
    st = idx.files.get(path)
    if st is None:
        raise ToolError(f"{path} is not structurally indexed (unsupported language or not programming)")
    syms = idx.outline(path)
    shown, more = _cap(syms, s.budget.max_tool_result_items)
    lines = [_sym_line(x) for x in shown]
    ev = [_ev("outline", path, 1, None, "\n".join(lines) or "(no symbols)", "parsed", "syntactic",
              {**prov, "key": st.sha256 or ""})]
    return ToolOutcome("ok" if syms else "empty",
                       {"evidence_id": ev[0].evidence_id, "parse_status": st.status, "symbols": lines,
                        "imports": [f"{i.module} (line {i.line})" for i in st.imports[:20]], "omitted": more}, ev,
                       limitations=[f"{path}: parse status {st.status}"] if st.status != "ok" else [])


def _symbol(idx, symbol_id: str, s: Session):
    sym = idx.symbol(symbol_id)
    if sym is None or not s.in_scope(sym.path):
        raise ToolError(f"unknown symbol_id {symbol_id} (use find_symbols or file_outline)")
    return sym


def _find_references(s: Session, a: ReferencesArgs, prov) -> ToolOutcome:
    idx = s.index()
    if a.symbol_id:
        _symbol(idx, a.symbol_id, s)
    flt = s.scoped_filter()
    try:
        r = idx.find_references(name=a.name, symbol_id=a.symbol_id, retrieval=s.retrieval,
                                budget=s.retrieval_budget(), filters=flt)
    except (KeyError, ValueError) as e:
        raise ToolError(str(e)) from None
    refs = [x for x in r.references if s.in_scope(x.path)]
    shown, more = _cap(refs, a.limit)
    ev = [_ev("reference", x.path, x.line, x.line, f"{x.kind}: {x.preview}", "parsed" if x.node_type else "matched",
              x.confidence, {**prov, "match_id": x.match_id, "symbol_id": a.symbol_id}) for x in shown]
    lim = [f"reference search {r.search_status}"] if r.truncated else []
    return ToolOutcome("ok" if refs else "empty",
                       {"references": [f"[{e.evidence_id}] {x.path}:{x.line} {x.kind} ({x.confidence}): {e.content[:120]}"
                                       for x, e in zip(shown, ev)], "excluded": r.excluded, "total": len(refs),
                        "omitted": more, "note": r.note}, ev, limitations=lim)


def _edges(s: Session, a: PathArgs, prov, direction: str) -> ToolOutcome:
    path = s.check_path(a.path)
    idx = s.index()
    edges = idx.dependencies(path) if direction == "out" else idx.dependents(path)
    edges = [e for e in edges if s.in_scope(e.source)]
    shown, more = _cap(edges, s.budget.max_tool_result_items)
    ev = [_ev("dependency", e.source, e.line, e.line,
              f"{e.source} imports {e.module} -> {e.kind} {e.target or e.package or ''}".strip(),
              "parsed", e.method, {**prov, "key": f"{e.module}->{e.target or e.package}"}) for e in shown]
    return ToolOutcome("ok" if edges else "empty",
                       {"edges": [f"[{x.evidence_id}] {x.content} (line {x.start_line})" for x in ev],
                        "omitted": more}, ev)


def _calls(s: Session, a: SymbolArgs, prov, direction: str) -> ToolOutcome:
    idx = s.index()
    sym = _symbol(idx, a.symbol_id, s)
    ev, lines = [], []
    if direction == "in":
        rows = [r for r in idx.callers(a.symbol_id) if s.in_scope(r["call"].path)]
        for r in rows[:s.budget.max_tool_result_items]:
            c, caller = r["call"], r["caller"]
            who = caller.qualified_name if caller else "<module>"
            ev.append(_ev("call", c.path, c.line, c.line, f"{who} calls {sym.qualified_name}", "parsed", r["confidence"],
                          {**prov, "symbol_id": a.symbol_id, "key": f"{c.path}:{c.line}:{c.col}"}))
            lines.append(f"[{ev[-1].evidence_id}] {c.path}:{c.line} {who}"
                         f"{' symbol_id=' + caller.symbol_id if caller else ''} ({r['confidence']})")
    else:
        rows = idx.callees(a.symbol_id)
        for r in rows[:s.budget.max_tool_result_items]:
            c = r["call"]
            cands = [d for d in r["candidates"] if s.in_scope(d.path)]
            target = ", ".join(f"{d.qualified_name} symbol_id={d.symbol_id}" for d in cands[:3]) or "unresolved"
            ev.append(_ev("call", c.path, c.line, c.line, f"{sym.qualified_name} calls {c.name} -> {target}", "parsed",
                          r["confidence"], {**prov, "symbol_id": a.symbol_id, "key": f"{c.path}:{c.line}:{c.col}"}))
            lines.append(f"[{ev[-1].evidence_id}] line {c.line}: {c.name} -> {target} ({r['confidence']}"
                         f"{', ambiguous' if r['ambiguous'] else ''})")
    return ToolOutcome("ok" if rows else "empty",
                       {"symbol": _sym_line(sym), "calls": lines, "omitted": max(0, len(rows) - len(lines)),
                        "note": "name-based call links, not type-resolved"}, ev)


def default_tools() -> list[Tool]:
    from .analysis import analysis_tools   # Sprint 5; imports this module, hence the late import
    return [
        Tool("list_files", "List inventoried files in scope, filtered by directory/language/extension/pattern.",
             ListFilesArgs, _list_files),
        Tool("search_text", "Literal or regex text search (ripgrep). Returns match_ids for read_excerpt.",
             SearchArgs, _search_text, "search"),
        Tool("read_excerpt", "Read a bounded, verified excerpt: by match_id, or by path and line range.",
             ReadExcerptArgs, _read_excerpt),
        Tool("search_and_read", "Search, then read excerpts around the first matches (one per file).",
             SearchAndReadArgs, _search_and_read, "search"),
        Tool("find_symbols", "Find class/function/method/... definitions by name (Tree-sitter index).",
             FindSymbolsArgs, _find_symbols, "structure"),
        Tool("file_outline", "Symbols and imports defined in one file.", PathArgs, _file_outline, "structure"),
        Tool("find_references", "Syntactically filtered references to a symbol (by symbol_id) or identifier.",
             ReferencesArgs, _find_references, "structure"),
        Tool("find_dependencies", "Imports of a file, resolved to internal files or external packages.",
             PathArgs, lambda s, a, p: _edges(s, a, p, "out"), "structure"),
        Tool("find_dependents", "Files that import the given file (or its package directory).",
             PathArgs, lambda s, a, p: _edges(s, a, p, "in"), "structure"),
        Tool("find_callers", "Call sites of a symbol (name-based, with link confidence).",
             SymbolArgs, lambda s, a, p: _calls(s, a, p, "in"), "structure"),
        Tool("find_callees", "Calls made inside a symbol, with candidate definitions.",
             SymbolArgs, lambda s, a, p: _calls(s, a, p, "out"), "structure"),
        *analysis_tools(),
    ]


# ---------- long-lived workspaces (MCP server, agent frameworks): caching, freshness, failure handling ----------
def cache_root() -> Path:
    """Per-user cache folder for Scout (never inside a repository)."""
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or os.path.join(Path.home(), ".cache")
    return Path(base) / "scout"


def _signature(state: ScoutState) -> dict[str, tuple]:
    return {f.path: (f.size, f.version.mtime_ns if f.version else 0) for f in state["inventory"].files}


def outcome_dict(out: ToolOutcome, max_evidence: int = 50) -> dict[str, Any]:
    """A tool result as plain JSON for other agents: bounded, with source locations on every evidence item."""
    return {"status": out.status, "summary": out.summary, "error": out.error, "limitations": out.limitations,
            "evidence": [{"evidence_id": e.evidence_id, "kind": e.kind, "path": e.path, "start_line": e.start_line,
                          "end_line": e.end_line, "content": e.content[:500], "verification": e.verification,
                          "confidence": e.confidence} for e in out.evidence[:max_evidence]],
            "evidence_omitted": max(0, len(out.evidence) - max_evidence)}


class Workspace:
    """One repository kept warm across many calls.

    Caches the Phase 1 state, one Session (search service + structural index) and the index on disk.
    Before a call, if the last check is older than `freshness_seconds`, the inventory is rebuilt and
    compared by (path, size, mtime); on change the search service is rebuilt and the index updates
    incrementally (unchanged files are reused). Each call gets a fresh time budget, an empty scope and a
    retry of a previously failed index build. Calls on one workspace are serialized.
    """

    def __init__(self, repo: str, budget: ExplorationBudget | None = None, freshness_seconds: float = 2.0,
                 cache_dir: str | os.PathLike | None = None, limits=None, disk_cache: bool = True):
        self.root = Path(repo).resolve(strict=True)
        if not self.root.is_dir():
            raise ToolError(f"not a directory: {repo}")
        self.budget = budget or ExplorationBudget()
        self.freshness_seconds = freshness_seconds
        self.limits = limits
        base = Path(cache_dir).resolve() if cache_dir else cache_root()
        key = hashlib.sha1(os.path.normcase(str(self.root)).encode()).hexdigest()[:16]
        inside = base == self.root or self.root in base.parents
        self.cache_file = base / "index" / f"{key}.json" if disk_cache and not inside else None
        self.lock = threading.RLock()
        self.calls = self.refreshes = 0
        self.state = self._discover()
        self.signature = _signature(self.state)
        self.checked = time.monotonic()
        self.session = Session(self.state, self.budget, time.monotonic() + self.budget.max_seconds,
                               index_factory=self._index_factory)

    def _discover(self) -> ScoutState:
        from ..graph import run_phase1
        st = run_phase1(str(self.root), "workspace", self.limits)
        if st.get("inventory") is None:
            raise ToolError("discovery failed: " + "; ".join(e["error"] for e in st.get("errors", []))[:300])
        return st

    def _index_factory(self, *a, **kw):
        from ..structure import CodeIndex
        return CodeIndex(*a, cache_path=self.cache_file, **kw)

    def ensure_fresh(self, force: bool = False) -> dict[str, Any]:
        if not force and time.monotonic() - self.checked < self.freshness_seconds:
            return {"checked": False, "changed_files": 0}
        new = self._discover()
        sig = _signature(new)
        self.checked = time.monotonic()
        changed = len(set(sig.items()) ^ set(self.signature.items()))
        if changed:
            self.state, self.signature = new, sig
            self.session.refresh(new)
            self.refreshes += 1
        return {"checked": True, "changed_files": changed}

    def _prepare(self, budget: ExplorationBudget | None = None) -> dict[str, Any]:
        fresh = self.ensure_fresh()
        s = self.session
        s.budget = budget or self.budget
        s.deadline = time.monotonic() + s.budget.max_seconds
        s.index_seconds, s.index_limitations = 0.0, []
        s.index_error = None                          # a failed index build is retried on the next call
        s.set_scope(ScopeSpec())
        return fresh

    def call(self, name: str, args: dict[str, Any] | None = None, registry: "ToolRegistry | None" = None) -> dict[str, Any]:
        """Run one registry tool. Expected failures come back as status failed/rejected, never raised."""
        with self.lock:
            self.calls += 1
            fresh = self._prepare()
            reg = registry or ToolRegistry()
            tool, parsed, err = reg.validate(self.session, name, args or {})
            if err:
                return {"status": "rejected", "error": err, "freshness": fresh}
            try:
                out = tool.handler(self.session, parsed, {"tool": name, "call_id": f"w{self.calls}", "iteration": 0})
            except ToolError as e:
                return {"status": "failed", "error": str(e), "freshness": fresh}
            return {**outcome_dict(out), "freshness": fresh}

    def explore(self, mission: str, llm=None, budget: ExplorationBudget | None = None,
                memory_dir: str | None = None) -> dict[str, Any]:
        """A full autonomous mission that reuses this workspace's discovery and index."""
        from .graph import run_exploration
        with self.lock:
            self.calls += 1
            budget = budget or ExplorationBudget()
            self._prepare(budget)
            try:
                return run_exploration(str(self.root), mission, llm=llm, budget=budget, phase1=self.state,
                                       session=self.session, memory_dir=memory_dir)
            finally:
                self.session.set_scope(ScopeSpec())

    def stats(self) -> dict[str, Any]:
        idx = self.session._index
        return {"files": len(self.state["inventory"].files), "calls": self.calls, "refreshes": self.refreshes,
                "index_loaded": idx is not None, "indexed_files": len(idx.files) if idx else 0,
                "disk_cache": self.cache_file is not None}
