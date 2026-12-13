"""CodeIndex: incremental Tree-sitter index over the Phase 1 inventory, plus symbol/dependency/call lookups."""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from ..context import to_jsonable
from ..repo_fs import BoundaryError, RepoFS
from ..schemas import FileVersion, Inventory, LanguageReport, ManifestReport, ScoutState
from .extract import extract
from .grammars import available, grammar_for, load
from .resolve import Resolver
from .schemas import (Call, DependencyEdge, FileStructure, Import, IndexStats, Location, StructureLimits, Symbol)

CACHE_SCHEMA = 2


def _fs_from_dict(d: dict) -> FileStructure:
    sym = lambda s: Symbol(**{**s, "location": Location(**s["location"]), "name_location": Location(**s["name_location"])})
    return FileStructure(**{**d, "version": FileVersion(**d["version"]) if d.get("version") else None,
                            "symbols": [sym(s) for s in d["symbols"]],
                            "imports": [Import(**{**i, "location": Location(**i["location"])}) for i in d["imports"]],
                            "calls": [Call(**c) for c in d["calls"]]})


class CodeIndex:
    def __init__(self, root: str, inventory: Inventory, languages: LanguageReport | None = None,
                 manifests: ManifestReport | None = None, limits: StructureLimits | None = None,
                 cache_path: str | os.PathLike | None = None):
        self.fs = RepoFS(root)
        self.inventory, self.languages, self.manifests = inventory, languages, manifests
        self.limits = limits or StructureLimits()
        self.cache_path = Path(cache_path).resolve() if cache_path else None
        if self.cache_path and (self.cache_path == self.fs.root or self.fs.root in self.cache_path.parents):
            raise ValueError("cache_path must be outside the repository (the repository is read-only)")
        self.files: dict[str, FileStructure] = {}
        self.edges: list[DependencyEdge] = []
        self.warnings: list[str] = []
        self.stats: IndexStats | None = None
        self.parse_count = 0          # files actually parsed over this object's lifetime (incrementality check)
        self._load_cache()
        self._derive()

    @classmethod
    def from_state(cls, state: ScoutState, **kw) -> "CodeIndex":
        if state.get("inventory") is None:
            raise ValueError("Phase 1 state has no inventory (mission invalid or inventory failed)")
        return cls(state["mission"].repo_path, state["inventory"], state.get("languages"), state.get("manifests"), **kw)

    # ---------- build / incremental update ----------
    def build(self) -> IndexStats:
        return self.update()

    def update(self, state: ScoutState | None = None) -> IndexStats:
        """(Re)index. With a new Phase 1 state, picks up added/removed files. Unchanged files are not re-read."""
        if state is not None:
            self.inventory, self.languages, self.manifests = state["inventory"], state.get("languages"), state.get("manifests")
        t0 = time.monotonic()
        deadline = t0 + self.limits.timeout_seconds
        by_file = self.languages.by_file if self.languages else {}
        aliases = self.languages.aliases if self.languages else {}
        status: Counter[str] = Counter()
        used: dict[str, dict] = {}
        skipped: Counter[str] = Counter()
        new: dict[str, FileStructure] = {}
        parsed = reused = rehashed = 0
        truncated, reason = False, None

        candidates = []
        for f in self.inventory.files:
            lang, kind = by_file.get(f.path, (None, None))
            # dynamic: detected language -> any discovered grammar; docs/config/data are not indexed for symbols
            g = grammar_for(lang, aliases.get(lang, ())) if kind == "programming" else None
            if g:
                candidates.append((f, g))
            elif kind == "programming":
                status["unsupported"] += 1
        if len(candidates) > self.limits.max_files:
            candidates, truncated, reason = candidates[:self.limits.max_files], True, "max_files"

        for i, (f, g) in enumerate(candidates):
            if time.monotonic() > deadline:
                truncated, reason = True, "timeout"
                for f2, _ in candidates[i:]:  # keep previous entries rather than silently dropping them
                    if f2.path in self.files:
                        new[f2.path] = self.files[f2.path]
                break
            prev = self.files.get(f.path)
            loaded = load(g.key)  # lazy: only grammars for languages present in the repo are loaded
            if loaded is None:
                new[f.path] = FileStructure(f.path, g.key, "grammar_missing", f.version, None, 0,
                                            detail=f"grammar from {g.origin} failed to load")
                status["grammar_missing"] += 1
                continue
            fp = loaded.fingerprint
            used.setdefault(g.key, {"origin": loaded.source.origin, "version": loaded.source.version,
                                    "queries": loaded.query_sources, "files": 0})["files"] += 1
            rv = self.fs.revalidate(f.path)
            if not rv.ok:
                skipped[rv.reason] += 1
                continue
            fresh = prev is not None and prev.language == g.key and prev.grammar_fp == fp
            if fresh and rv.version.same_as(prev.version):
                new[f.path] = prev
                reused += 1
                status[prev.status] += 1
                continue
            if rv.version.size > self.limits.max_file_bytes:
                new[f.path] = FileStructure(f.path, g.key, "too_large", rv.version, None, 0, grammar_fp=fp,
                                            detail=f"{rv.version.size} bytes > max_file_bytes")
                status["too_large"] += 1
                continue
            try:
                with self.fs.open_validated(f.path) as (fh, rv2):
                    data = fh.read(self.limits.max_file_bytes + 1)
                    version = rv2.version
            except (BoundaryError, OSError) as e:
                skipped["unreadable"] += 1
                self.warnings.append(f"{f.path}: {e}")
                continue
            sha = hashlib.sha256(data).hexdigest()
            if fresh and prev.sha256 == sha:  # touched but identical: no re-parse
                prev.version = version
                new[f.path] = prev
                rehashed += 1
                status[prev.status] += 1
                continue
            try:
                st = extract(f.path, data, loaded, self.limits)
            except Exception as e:  # a grammar/query bug must not abort the whole index
                st = FileStructure(f.path, g.key, "failed", None, sha, 0, detail=f"{type(e).__name__}: {e}"[:300])
            st.version, st.grammar_fp = version, fp
            new[f.path] = st
            parsed += 1
            self.parse_count += 1
            status[st.status] += 1

        removed = len(set(self.files) - set(new))
        dirty = bool(parsed or rehashed or removed or set(new) != set(self.files)) or any(
            st.status in ("too_large", "grammar_missing") and self.files.get(p) is not st for p, st in new.items())
        self.files = dict(sorted(new.items()))
        self._derive()
        self.stats = IndexStats(len(candidates), parsed, reused, rehashed, removed, dict(sorted(status.items())),
                                dict(sorted(skipped.items())), truncated, reason,
                                round(time.monotonic() - t0, 3), {"discovered": available(), "used": dict(sorted(used.items()))})
        if self.cache_path and (dirty or not self.cache_path.is_file()):
            self.save()  # unchanged index: the cache is not rewritten
        return self.stats

    def _derive(self) -> None:
        self.by_id: dict[str, Symbol] = {}
        self.by_name: dict[str, list[Symbol]] = {}
        self.calls_by_name: dict[str, list[Call]] = {}
        self.calls_by_caller: dict[str, list[Call]] = {}
        for st in self.files.values():
            for s in st.symbols:
                self.by_id[s.symbol_id] = s
                self.by_name.setdefault(s.name, []).append(s)
            for c in st.calls:
                self.calls_by_name.setdefault(c.name, []).append(c)
                if c.caller_id:
                    self.calls_by_caller.setdefault(c.caller_id, []).append(c)
        resolver = Resolver({f.path for f in self.inventory.files}, self.manifests)
        # Resolution is recomputed over every file each build: a new file can resolve an old import.
        self.edges = [resolver.resolve(i) for st in self.files.values() for i in st.imports]
        self.provides: dict[str, set[str]] = {   # names a file defines at top level or imports (re-exports)
            p: {x.name for x in st.symbols if x.parent_id is None} | {n for i in st.imports for n in i.names + i.aliases}
            for p, st in self.files.items()}
        self.files_in_dir: dict[str, list[str]] = {}
        for p in self.files:
            self.files_in_dir.setdefault(p.rsplit("/", 1)[0] if "/" in p else ".", []).append(p)
        self.out_edges: dict[str, list[DependencyEdge]] = {}
        self.in_edges: dict[str, list[DependencyEdge]] = {}
        for e in self.edges:
            self.out_edges.setdefault(e.source, []).append(e)
            if e.target:
                self.in_edges.setdefault(e.target, []).append(e)

    # ---------- cache ----------
    def save(self) -> None:
        assert self.cache_path is not None
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": CACHE_SCHEMA, "root": str(self.fs.root), "files": [asdict(f) for f in self.files.values()]}
        tmp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), "utf-8")
        os.replace(tmp, self.cache_path)  # atomic: a crash never leaves a half-written cache

    def _load_cache(self) -> None:
        if not self.cache_path or not self.cache_path.is_file():
            return
        try:
            d = json.loads(self.cache_path.read_text("utf-8"))
            if d.get("schema") != CACHE_SCHEMA or d.get("root") != str(self.fs.root):
                self.warnings.append("cache ignored: different schema or repository root")
                return
            self.files = {x["path"]: _fs_from_dict(x) for x in d["files"]}
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.files = {}
            self.warnings.append(f"cache ignored: unreadable ({type(e).__name__})")

    # ---------- symbol lookup ----------
    def find_symbols(self, name: str | None = None, kind: str | Iterable[str] | None = None, path: str | None = None,
                     exported: bool | None = None, match: str = "exact", case_sensitive: bool = True,
                     limit: int | None = None) -> list[Symbol]:
        """Match on name, or on qualified name when `name` contains a dot (e.g. "Server.start")."""
        kinds = {kind} if isinstance(kind, str) else set(kind) if kind else None
        norm = (lambda x: x) if case_sensitive else str.casefold
        want = norm(name) if name else None
        pool = self.by_name.get(name, []) if name and match == "exact" and case_sensitive and "." not in name \
            else self.by_id.values()
        out = []
        for s in pool:
            if want is not None:
                field = norm(s.qualified_name if "." in name else s.name)
                ok = field == want if match == "exact" else field.startswith(want) if match == "prefix" else want in field
                if not ok:
                    continue
            if kinds and s.kind not in kinds:
                continue
            if path and not (s.path == path or s.path.startswith(path.rstrip("/") + "/")):
                continue
            if exported is not None and s.exported != exported:
                continue
            out.append(s)
        out.sort(key=lambda s: (s.path, s.location.start_byte))
        return out[:limit] if limit else out

    def symbol(self, symbol_id: str) -> Symbol | None:
        return self.by_id.get(symbol_id)

    def outline(self, path: str) -> list[Symbol]:
        st = self.files.get(path)
        return list(st.symbols) if st else []

    def symbol_at(self, path: str, line: int) -> Symbol | None:
        """Innermost symbol whose definition spans `line`."""
        best = None
        for s in self.outline(path):
            if s.location.start_line <= line <= s.location.end_line:
                if best is None or s.location.start_byte >= best.location.start_byte:
                    best = s
        return best

    # ---------- dependency relationships ----------
    def dependencies(self, path: str) -> list[DependencyEdge]:
        return list(self.out_edges.get(path, []))

    def _reaches(self, e: DependencyEdge, path: str) -> bool:
        """An edge reaches `path` if it targets it, or targets its directory and imports the whole directory
        (no names) or a name that `path` defines or itself imports."""
        if e.target == path:
            return True
        parent = path.rsplit("/", 1)[0] if "/" in path else "."
        return e.target == parent and parent != path and (not e.names or bool(set(e.names) & self.provides.get(path, set())))

    def dependents(self, path: str) -> list[DependencyEdge]:
        """Edges into `path`, including directory imports that reach it (see _reaches)."""
        parent = path.rsplit("/", 1)[0] if "/" in path else "."
        out = self.in_edges.get(path, []) + [e for e in self.in_edges.get(parent, []) if self._reaches(e, path)]
        return sorted(out, key=lambda e: (e.source, e.line))

    def linked(self, src: str, dst: str) -> bool:
        """Does `src` import `dst` (directly, or through a directory import that reaches it)?"""
        return any(self._reaches(e, dst) for e in self.out_edges.get(src, []))

    def reexport_linked(self, src: str, dst: str) -> bool:
        """One hop: `src` imports a file, or a file directly inside an imported directory, that imports `dst`."""
        for e in self.out_edges.get(src, []):
            if not e.target or e.target == src:
                continue
            via = [e.target] if e.target in self.files else self.files_in_dir.get(e.target, [])
            if any(v != src and self.linked(v, dst) for v in via):
                return True
        return False

    def link_confidence(self, src: str, dst: str) -> str:
        if src == dst:
            return "same_file"
        if self.linked(src, dst):
            return "import_linked"
        return "reexport_linked" if self.reexport_linked(src, dst) else "name_only"

    def dependency_graph(self, include_external: bool = False) -> dict[str, Any]:
        edges = Counter()
        for e in self.edges:
            if e.kind == "internal":
                edges[(e.source, e.target)] += 1
            elif include_external and e.kind == "external":
                edges[(e.source, f"{e.kind}:{e.package}")] += 1
        nodes = sorted({n for pair in edges for n in pair})
        return {"nodes": nodes, "edges": [{"source": s, "target": t, "imports": n} for (s, t), n in sorted(edges.items())]}

    def external_packages(self) -> list[dict[str, Any]]:
        agg: dict[tuple[str, str], dict] = {}
        for e in self.edges:
            if e.kind == "external":
                a = agg.setdefault((e.kind, e.package), {"package": e.package, "kind": e.kind, "declared": e.declared,
                                                          "importers": set()})
                a["importers"].add(e.source)
                if e.declared:
                    a["declared"] = True
        return [{**a, "importers": sorted(a["importers"])} for _, a in sorted(agg.items())]

    # ---------- call relationships (name-based) ----------
    def callers(self, symbol_id: str) -> list[dict[str, Any]]:
        s = self.by_id[symbol_id]
        out = []
        for c in self.calls_by_name.get(s.name, []):
            if c.caller_id == symbol_id:
                continue  # recursion is reported by callees(), not as a caller
            out.append({"call": c, "caller": self.by_id.get(c.caller_id) if c.caller_id else None,
                        "confidence": self.link_confidence(c.path, s.path)})
        rank = {"same_file": 0, "import_linked": 1, "reexport_linked": 2, "name_only": 3}
        return sorted(out, key=lambda x: (rank[x["confidence"]], x["call"].path, x["call"].line))

    def callees(self, symbol_id: str) -> list[dict[str, Any]]:
        """Calls made inside the symbol, each with candidate definitions in the best confidence tier."""
        out = []
        for c in self.calls_by_caller.get(symbol_id, []):
            tiers: dict[str, list[Symbol]] = {}
            for d in self.by_name.get(c.name, []):
                tiers.setdefault(self.link_confidence(c.path, d.path), []).append(d)
            tier = next((t for t in ("same_file", "import_linked", "reexport_linked", "name_only") if t in tiers), None)
            cands = tiers.get(tier, []) if tier else []
            out.append({"call": c, "candidates": cands, "confidence": tier or "unresolved",
                        "ambiguous": len(cands) > 1})
        return out

    # ---------- references (Phase 2 search + Tree-sitter filtering) ----------
    def find_references(self, name: str | None = None, symbol_id: str | None = None, retrieval=None, **kw):
        from .references import find_references
        if retrieval is None:
            from ..retrieval import RetrievalService
            retrieval = RetrievalService(str(self.fs.root), self.inventory, self.languages, self.manifests)
        return find_references(self, retrieval, name=name, symbol_id=symbol_id, **kw)

    # ---------- compact, model-ready view ----------
    def compact(self) -> dict[str, Any]:
        n = self.limits.compact_limit
        kinds = Counter(s.kind for s in self.by_id.values())
        # public: exported, or no visibility syntax at all (exported=None); private (False) is left out
        exported = [s for s in self.by_id.values() if s.exported is not False and s.parent_id is None]
        exported.sort(key=lambda s: (s.path, s.location.start_line))
        fan_in = Counter(e.target for e in self.edges if e.kind == "internal")
        ext = self.external_packages()
        return to_jsonable({
            "stats": self.stats,
            "symbols_by_kind": dict(sorted(kinds.items())),
            "top_level_public": [f"{s.kind} {s.qualified_name} ({s.path}:{s.location.start_line})" for s in exported[:n]],
            "omitted_public": max(0, len(exported) - n),
            "most_imported_internal": [f"{t} <- {c} imports" for t, c in fan_in.most_common(n)],
            "external_packages": [f"{p['package']}{'' if p['declared'] in (True, None) else ' (undeclared)'}"
                                  for p in ext if p["kind"] == "external"][:n],
            "unresolved_imports": sum(1 for e in self.edges if e.kind == "unresolved"),
            "partial_files": [p for p, st in self.files.items() if st.status != "ok"][:n],
            "note": "structure from Tree-sitter syntax; call/reference links are name-based, not type-resolved",
        })
