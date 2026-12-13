"""Import resolution: one ecosystem-agnostic algorithm over the inventory paths and Phase 1 manifests.

An import becomes:
  internal    a repository file or directory (relative, anchored, workspace package, or path search)
  external    not in the repository; `declared` says whether a nearby manifest lists it
  unresolved  a relative/anchored import whose target does not exist (never guessed)
Module text is split on the separator it uses ("/", "::", "\\", or "." for dotted names). Nothing here knows
any language: there is no stdlib list; the standard library shows up as external, undeclared.
"""
from __future__ import annotations

import posixpath
import re

from ..schemas import ManifestReport
from .schemas import DependencyEdge, Import


def _norm_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def _parent(p: str) -> str:
    return p.rsplit("/", 1)[0] if "/" in p else "."


def _join(*parts: str) -> str:
    keep = [p for p in parts if p not in ("", ".")]
    return posixpath.normpath(posixpath.join(*keep)) if keep else "."


def _ancestors(path: str) -> list[str]:
    out, d = [], _parent(path)
    while True:
        out.append(d)
        if d == ".":
            return out
        d = _parent(d)


def _segments(mod: str) -> list[str]:
    for sep in ("/", "::", "\\"):
        if sep in mod:
            return [s for s in mod.split(sep) if s not in ("", ".")]
    return [s for s in mod.split(".") if s] if "." in mod.strip(".") else [mod] if mod else []


class Resolver:
    def __init__(self, files: set[str], manifests: ManifestReport | None):
        self.files = files
        self.dirs = {"."}
        for f in files:
            d = _parent(f)
            while d not in self.dirs:
                self.dirs.add(d)
                d = _parent(d)
        self.by_stem: dict[str, list[str]] = {}       # "a/b" -> ["a/b.py"]: imports omit extensions
        self.by_tail: dict[str, list[str]] = {}       # last path segment (stem or dir) -> paths, for path search
        for f in sorted(files):
            if "." in f.rsplit("/", 1)[-1].strip("."):
                stem = f.rsplit(".", 1)[0]
                self.by_stem.setdefault(stem, []).append(f)
                self.by_tail.setdefault(stem.rsplit("/", 1)[-1], []).append(stem)
        for d in sorted(self.dirs - {"."}):
            self.by_tail.setdefault(d.rsplit("/", 1)[-1], []).append(d)
        mans = manifests.manifests if manifests else []
        self.roots = sorted({m.project_root for m in mans} | {"."}, key=lambda r: (-r.count("/"), r))
        self.deps: dict[str, set[str]] = {}           # project root -> declared dependency names (normalized)
        self.raw_deps: dict[str, set[str]] = {}       # as written (path-like module names)
        self.packages: list[tuple[str, str]] = []     # (declared package/module name, project root)
        for m in mans:
            declared = m.metadata.get("dependencies", [])
            self.deps.setdefault(m.project_root, set()).update(_norm_pkg(d) for d in declared)
            self.raw_deps.setdefault(m.project_root, set()).update(declared)
            if m.metadata.get("name"):
                self.packages.append((m.metadata["name"], m.project_root))
        self.packages.sort(key=lambda x: -len(x[0]))

    def _edge(self, imp, kind, method, target=None, package=None, declared=None) -> DependencyEdge:
        return DependencyEdge(imp.path, imp.module, kind, target, package, imp.line, method, declared,
                              [n for n in imp.names if n != "*"])

    # ---------- path lookup ----------
    def _target(self, base: str, segs: list[str], bare: bool = False) -> str | None:
        """Longest prefix of `segs` under `base` that is a file (with or without extension) or a directory.
        `bare`: the module is one extensionless word, so its first segment may only be a directory."""
        for k in range(len(segs), 0, -1):
            p = _join(base, *segs[:k])
            if p.startswith(".."):
                return None
            if bare and k == 1:
                if p in self.dirs and p != ".":
                    return p
                continue
            for cand in (p, p.rsplit(".", 1)[0] if "." in p.rsplit("/", 1)[-1] else None):
                if cand is None:
                    continue
                if cand in self.files:
                    return cand
                hits = self.by_stem.get(cand, [])
                if hits:
                    return hits[0]
                if cand in self.dirs and cand != ".":
                    return cand
        return None

    def _search(self, imp: Import, segs: list[str], bare: bool = False) -> str | None:
        """Absolute module: under the importer's ancestors (nearest first), then anywhere in the repository
        whose path ends with the module's segments, among files of the importer's own extension."""
        for base in _ancestors(imp.path):
            hit = self._target(base, segs, bare)
            if hit:
                return hit
        ext = "." + imp.path.rsplit(".", 1)[-1] if "." in imp.path.rsplit("/", 1)[-1] else ""
        same = lambda p: any(f.endswith(ext) for f in self.by_stem.get(p, [])) or \
            (p in self.dirs and any(f.startswith(p + "/") and f.endswith(ext) for f in self.files))
        for k in range(len(segs), 0, -1):
            suffix = "/".join(segs[:k])
            cands = [p for p in self.by_tail.get(segs[k - 1], []) if (p == suffix or p.endswith("/" + suffix)) and same(p)
                     and (not (bare and k == 1) or p in self.dirs)]
            if cands:   # nearest to the importer
                best = max(cands, key=lambda p: (len(posixpath.commonprefix([p, imp.path])), -len(p)))
                if bare and k == 1:
                    return best
                return next((f for f in self.by_stem.get(best, []) if f.endswith(ext)), best)
        return None

    # ---------- resolution ----------
    def resolve(self, imp: Import) -> DependencyEdge:
        mod = imp.module.strip().strip("\"'<>`;")
        if not mod or len(mod) > 300:
            return self._edge(imp, "unresolved", "empty_or_too_long")
        names = [n for n in imp.names if n != "*"]
        here = _parent(imp.path)

        # relative: "./x", "../x", ".", or leading dots (".x", "..x")
        if mod.startswith("./") or mod.startswith("../") or mod in (".", ".."):
            base = _join(here, mod)
            if base.startswith(".."):
                return self._edge(imp, "unresolved", "relative_outside_repo")
            hit = next((t for t in [self._target(base, [n]) for n in names] if t), None) or \
                (base if base in self.dirs else self._target(_parent(base), [base.rsplit("/", 1)[-1]]))
            return self._edge(imp, "internal", "relative", target=hit) if hit else self._edge(imp, "unresolved", "relative")
        if mod.startswith("."):
            level = len(mod) - len(mod.lstrip("."))
            base = here
            for _ in range(level - 1):
                base = _parent(base)
            segs = _segments(mod[level:])
            hit = next((t for t in [self._target(base, segs + [n]) for n in names] if t), None) or \
                self._target(base, segs)
            return self._edge(imp, "internal", "relative", target=hit) if hit else self._edge(imp, "unresolved", "relative")

        segs = _segments(mod)
        # anchored: a leading keyword segment (crate::, self::, super::) means "from the importer's tree"
        if imp.anchor and segs and segs[0] == imp.anchor:
            rest = segs[1:]
            for base in _ancestors(imp.path):
                hit = self._target(base, rest) if rest else None
                if hit:
                    return self._edge(imp, "internal", "anchored", target=hit)
            return self._edge(imp, "unresolved", "anchored")

        # a package/module declared by a manifest in this repository (workspace package, module path)
        # (a root project's own name is skipped when nothing follows it: `import app` must still be path-searched)
        for name, root in self.packages:
            sep = next((s for s in ("/", "::", ".") if mod.startswith(name + s)), None)
            if mod != name and sep is None or mod == name and root == ".":
                continue
            rest = _segments(mod[len(name) + len(sep):]) if sep else []
            hit = self._target(root, rest) if rest else root
            if hit:
                return self._edge(imp, "internal", "workspace_package", target=hit, package=name)

        # one extensionless word (`typing`, `json`, `react`) is found by the language's search path, not by the
        # folder layout: only a package directory of that name counts; a same-named file (typing.py shims,
        # vendored copies) would turn standard-library and third-party imports into false internal edges
        bare = len(segs) == 1 and not any(c in mod for c in "./\\:")
        hit = next((t for t in [self._search(imp, segs + [n], bare) for n in names] if t), None) or \
            self._search(imp, segs, bare)
        if hit:
            return self._edge(imp, "internal", "path_search", target=hit)

        roots = [r for r in self.roots if r == "." or imp.path.startswith(r + "/")]
        raw = next((d for r in roots for d in sorted(self.raw_deps.get(r, set()), key=len, reverse=True)
                    if mod == d or any(mod.startswith(d + s) for s in ("/", "::", "."))), None)
        top = segs[0] if segs else mod
        if raw:
            return self._edge(imp, "external", "declared_dependency", package=raw, declared=True)
        declared = any(_norm_pkg(top) in self.deps.get(r, set()) for r in roots)
        return self._edge(imp, "external", "not_in_repository", package=top, declared=declared)
