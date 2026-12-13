"""Import resolution: map each import to an internal file/package, the stdlib, or an external package.

Deterministic, file-system-free: works only from the inventory paths and Phase 1 manifests.
"""
from __future__ import annotations

import posixpath
import re
import sys

from ..schemas import ManifestReport
from .schemas import DependencyEdge, Import

JS_EXTS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".d.ts", ".json")
NODE_BUILTINS = frozenset("""assert async_hooks buffer child_process cluster console constants crypto dgram dns domain
events fs http http2 https inspector module net os path perf_hooks process punycode querystring readline repl
stream string_decoder timers tls trace_events tty url util v8 vm wasi worker_threads zlib""".split())


def _norm_pkg(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def _parent(p: str) -> str:
    return p.rsplit("/", 1)[0] if "/" in p else "."


def _join(*parts: str) -> str:
    return posixpath.normpath(posixpath.join(*[p for p in parts if p not in ("", ".")])) if any(
        p not in ("", ".") for p in parts) else "."


class Resolver:
    def __init__(self, files: set[str], manifests: ManifestReport | None):
        self.files = files
        self.dirs = {"."}
        for f in files:
            d = _parent(f)
            while d not in self.dirs:
                self.dirs.add(d)
                d = _parent(d)
        mans = manifests.manifests if manifests else []
        self.roots = sorted({m.project_root for m in mans} | {"."}, key=lambda r: (-r.count("/"), r))
        self.deps: dict[str, set[str]] = {}       # normalized names (Python/npm/Rust comparisons)
        self.raw_deps: dict[str, set[str]] = {}   # as written (Go module paths)
        self.js_packages: dict[str, str] = {}
        self.go_modules: list[tuple[str, str]] = []
        for m in mans:
            self.deps.setdefault(m.project_root, set()).update(_norm_pkg(d) for d in m.metadata.get("dependencies", []))
            self.raw_deps.setdefault(m.project_root, set()).update(m.metadata.get("dependencies", []))
            name = m.metadata.get("name")
            if m.ecosystem == "node" and m.path.endswith("package.json") and name:
                self.js_packages[name] = m.project_root
            if m.ecosystem == "go" and m.path.endswith("go.mod") and name:
                self.go_modules.append((name, m.project_root))
        self.go_modules.sort(key=lambda x: -len(x[0]))
        self.py_roots = [r for r in dict.fromkeys(x for root in ["."] + self.roots for x in (root, _join(root, "src")))
                         if r in self.dirs]
        self.by_basename: dict[str, list[str]] = {}
        self.by_stem: dict[str, list[str]] = {}   # "a/b" -> ["a/b.h"]: extension-less import forms
        for f in sorted(files):
            base = f.rsplit("/", 1)[-1]
            self.by_basename.setdefault(base, []).append(f)
            if "." in base.strip("."):
                self.by_stem.setdefault(f.rsplit(".", 1)[0], []).append(f)

    def _ancestor_roots(self, path: str) -> list[str]:
        return [r for r in self.roots if r == "." or path.startswith(r + "/")]

    def _declared(self, path: str, pkg: str) -> bool:
        n = _norm_pkg(pkg)
        return any(n in self.deps.get(r, set()) for r in self._ancestor_roots(path))

    def resolve(self, imp: Import, lang: str) -> DependencyEdge:
        fn = {"python": self._python, "javascript": self._js, "typescript": self._js, "tsx": self._js,
              "go": self._go, "rust": self._rust, "java": self._java}.get(lang, self._generic)
        return fn(imp)

    # ---------- any other language: ecosystem-agnostic path matching ----------
    def _generic(self, imp: Import) -> DependencyEdge:
        """Try the module as a path (relative to the importer, then the repo root), with or without an
        extension, then as a dotted path. No ecosystem rules: anything else stays unresolved, never guessed."""
        mod = imp.module.strip().strip("\"'<>`;")
        if not mod or len(mod) > 300:
            return self._edge(imp, "unresolved", "generic")
        here = _parent(imp.path)
        forms = [mod] + ([mod.replace(".", "/")] if "/" not in mod and "." in mod.strip(".") else []) \
            + ([mod.replace("::", "/")] if "::" in mod else []) + ([mod.replace("\\", "/")] if "\\" in mod else [])
        for form in forms:
            for base in (here, "."):
                cand = _join(base, form)
                if cand.startswith(".."):
                    continue
                if cand in self.files:
                    return self._edge(imp, "internal", "generic_path", target=cand)
                hits = self.by_stem.get(cand, [])
                if len(hits) == 1:
                    return self._edge(imp, "internal", "generic_path_ext", target=hits[0])
                if cand in self.dirs and cand != ".":
                    return self._edge(imp, "internal", "generic_directory", target=cand)
        return self._edge(imp, "unresolved", "generic")

    def _edge(self, imp, kind, method, target=None, package=None, declared=None):
        return DependencyEdge(imp.path, imp.module, kind, target, package, imp.line, method, declared)

    # ---------- Python ----------
    def _py_module(self, base: str, dotted: str) -> str | None:
        rel = dotted.replace(".", "/")
        for cand in (_join(base, rel + ".py"), _join(base, rel, "__init__.py")):
            if cand in self.files:
                return cand
        return None

    def _python(self, imp: Import) -> DependencyEdge:
        mod = imp.module
        if mod.startswith("."):
            level = len(mod) - len(mod.lstrip("."))
            base = _parent(imp.path)
            for _ in range(level - 1):
                base = _parent(base)
            rest = mod[level:]
            for dotted in [f"{rest}.{n}" if rest else n for n in imp.names] + ([rest] if rest else []):
                hit = self._py_module(base, dotted)
                if hit:
                    return self._edge(imp, "internal", "python_relative", target=hit)
            if not rest and _join(base, "__init__.py") in self.files:
                return self._edge(imp, "internal", "python_relative", target=_join(base, "__init__.py"))
            return self._edge(imp, "unresolved", "python_relative")
        for root in self.py_roots:
            for dotted in [f"{mod}.{n}" for n in imp.names] + [mod]:
                hit = self._py_module(root, dotted)
                if hit:
                    return self._edge(imp, "internal", "python_module_path", target=hit)
        top = mod.split(".", 1)[0]
        if top in sys.stdlib_module_names:
            return self._edge(imp, "stdlib", "python_stdlib", package=top)
        # Distribution and import names can differ (PyYAML -> yaml): declared=False means "not found by name".
        return self._edge(imp, "external", "python_top_level", package=top, declared=self._declared(imp.path, top))

    # ---------- JavaScript / TypeScript ----------
    def _js_file(self, base: str) -> str | None:
        stem = re.sub(r"\.(m|c)?jsx?$", "", base)
        for cand in [base] + [stem + e for e in JS_EXTS] + [_join(base, "index" + e) for e in JS_EXTS]:
            if cand in self.files:
                return cand
        return None

    def _js(self, imp: Import) -> DependencyEdge:
        mod = imp.module
        if mod.startswith("./") or mod.startswith("../") or mod in (".", ".."):
            target = _join(_parent(imp.path), mod)
            if target.startswith(".."):
                return self._edge(imp, "unresolved", "js_relative_outside_repo")
            hit = self._js_file(target)
            if hit:
                return self._edge(imp, "internal", "js_relative", target=hit)
            return self._edge(imp, "unresolved", "js_relative")
        if mod.startswith("node:") or mod.split("/", 1)[0] in NODE_BUILTINS:
            return self._edge(imp, "stdlib", "node_builtin", package=mod.removeprefix("node:").split("/", 1)[0])
        parts = mod.split("/")
        pkg = "/".join(parts[:2]) if mod.startswith("@") else parts[0]
        if pkg in self.js_packages:
            root = self.js_packages[pkg]
            sub = mod[len(pkg):].lstrip("/")
            hit = self._js_file(_join(root, sub)) if sub else None
            return self._edge(imp, "internal", "workspace_package", target=hit or root, package=pkg)
        # shortcut: tsconfig "paths"/baseUrl aliases are not read; aliased imports show as external, undeclared.
        return self._edge(imp, "external", "npm_package", package=pkg, declared=self._declared(imp.path, pkg))

    # ---------- Go ----------
    def _go(self, imp: Import) -> DependencyEdge:
        mod = imp.module
        for name, root in self.go_modules:
            if mod == name or mod.startswith(name + "/"):
                target = _join(root, mod[len(name):].lstrip("/"))
                if target in self.dirs:
                    return self._edge(imp, "internal", "go_module", target=target, package=name)
                return self._edge(imp, "unresolved", "go_module", package=name)
        if "." not in mod.split("/", 1)[0]:
            return self._edge(imp, "stdlib", "go_stdlib", package=mod)
        declared = any(mod == d or mod.startswith(d + "/") for r in self._ancestor_roots(imp.path)
                       for d in self.raw_deps.get(r, set()))
        return self._edge(imp, "external", "go_module_path", package=mod, declared=declared)

    # ---------- Rust ----------
    def _rust(self, imp: Import) -> DependencyEdge:
        path = imp.module.split("::{", 1)[0].split(" as ", 1)[0].strip()
        segs = [s for s in path.split("::") if s and s != "*"]
        if not segs:
            return self._edge(imp, "unresolved", "rust_use")
        first = segs[0]
        if first in ("std", "core", "alloc"):
            return self._edge(imp, "stdlib", "rust_std", package=first)
        if first in ("crate", "self", "super"):
            crate = next((r for r in self._ancestor_roots(imp.path)), ".")
            if first == "crate":
                base = _join(crate, "src")
            else:
                stem = imp.path.rsplit("/", 1)[-1].removesuffix(".rs")
                base = _parent(imp.path) if stem in ("mod", "lib", "main") else _join(_parent(imp.path), stem)
                if first == "super":
                    base = _parent(base)
            rest = segs[1:]
            for k in range(len(rest), 0, -1):  # longest module prefix that exists as a file
                stem = _join(base, *rest[:k])
                for cand in (stem + ".rs", _join(stem, "mod.rs")):
                    if cand in self.files:
                        return self._edge(imp, "internal", "rust_module_path", target=cand)
            for root_file in ("lib.rs", "main.rs", "mod.rs"):
                if _join(base, root_file) in self.files:
                    return self._edge(imp, "internal", "rust_module_path", target=_join(base, root_file))
            return self._edge(imp, "unresolved", "rust_module_path")
        return self._edge(imp, "external", "rust_crate", package=first, declared=self._declared(imp.path, first))

    # ---------- Java ----------
    def _java(self, imp: Import) -> DependencyEdge:
        mod = imp.module.removeprefix("static ").strip()
        if mod.split(".", 1)[0] in ("java", "javax", "jdk", "sun"):
            return self._edge(imp, "stdlib", "java_platform", package=mod.rsplit(".", 1)[0])
        if mod.endswith(".*"):
            suffix = mod[:-2].replace(".", "/")
            hit = next((d for d in sorted(self.dirs) if d == suffix or d.endswith("/" + suffix)), None)
            if hit:
                return self._edge(imp, "internal", "java_package_dir", target=hit)
        else:
            segs = mod.split(".")
            for k in (len(segs), len(segs) - 1):  # class import, or static member import
                if k < 1:
                    continue
                suffix = "/".join(segs[:k]) + ".java"
                cands = sorted(p for p in self.by_basename.get(suffix.rsplit("/", 1)[-1], [])
                               if p == suffix or p.endswith("/" + suffix))
                if cands:
                    return self._edge(imp, "internal", "java_class_path", target=cands[0])
        # shortcut: Maven/Gradle manifests are not parsed in Phase 1, so declared is unknown (None).
        return self._edge(imp, "external", "java_package", package=mod.rsplit(".", 1)[0])
