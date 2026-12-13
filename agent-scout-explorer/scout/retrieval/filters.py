"""Inventory-backed file filtering. The Phase 1 inventory is the only source of candidate files."""
from __future__ import annotations

from collections import Counter

import pathspec

from ..detect import lookup
from ..schemas import Inventory, LanguageReport, ManifestReport
from .schemas import EligibleFile, FileFilter, FilterResult


def normalize_rel(p: str) -> str:
    """Accept Windows or POSIX separators; return a repo-relative POSIX path or raise ValueError."""
    q = p.replace("\\", "/").strip()
    while q.startswith("./"):
        q = q[2:]
    q = q.rstrip("/")
    if q in ("", "."):
        return "."
    if q.startswith("/") or ":" in q or any(part in ("..", "") for part in q.split("/")):
        raise ValueError(f"not a repository-relative path: {p!r}")
    return q


def _under(path: str, d: str) -> bool:
    return d == "." or path == d or path.startswith(d + "/")


def filter_files(inv: Inventory, flt: FileFilter, languages: LanguageReport | None = None,
                 manifests: ManifestReport | None = None) -> FilterResult:
    errors: list[str] = []
    excluded: Counter[str] = Counter()
    by_file = languages.by_file if languages else {}

    def norm_all(xs, what):
        out = []
        for x in xs:
            try:
                out.append(normalize_rel(x))
            except ValueError as e:
                errors.append(f"{what}: {e}")
        return out

    paths = set(norm_all(flt.paths, "paths"))
    dirs = norm_all(flt.directories, "directories")
    root = None
    if flt.project_root is not None:
        r = norm_all([flt.project_root], "project_root")
        root = r[0] if r else None
    if errors:  # an invalid scope must not silently widen to the whole repository
        return FilterResult([], len(inv.files), not inv.truncated, {}, errors)

    nested = []
    if root is not None and flt.exclude_nested_projects and manifests:
        nested = [p["path"] for p in manifests.project_roots if p["path"] != root and _under(p["path"], root)]
    inc = pathspec.GitIgnoreSpec.from_lines(flt.include) if flt.include else None
    exc = pathspec.GitIgnoreSpec.from_lines(flt.exclude) if flt.exclude else None
    canon = lambda n: ((lookup(n).name if lookup(n) else n) or "").casefold()  # "py", "python3" -> "python"
    langs = {canon(l) for l in flt.languages}
    exts = {(e if e.startswith(".") else "." + e).lower() for e in flt.extensions}
    cats = {c.casefold() for c in flt.categories}

    files = []
    for f in inv.files:
        lang, cat = by_file.get(f.path, (None, "unknown"))
        if cat == "binary":
            excluded["binary_content"] += 1
        elif paths and f.path not in paths:
            excluded["paths"] += 1
        elif dirs and not any(_under(f.path, d) for d in dirs):
            excluded["directories"] += 1
        elif root is not None and not _under(f.path, root):
            excluded["project_root"] += 1
        elif any(_under(f.path, n) for n in nested):
            excluded["nested_project"] += 1
        elif inc and not inc.match_file(f.path):
            excluded["include"] += 1
        elif exc and exc.match_file(f.path):
            excluded["exclude"] += 1
        elif langs and canon(lang or "") not in langs:
            excluded["language"] += 1
        elif exts and f.ext not in exts:
            excluded["extension"] += 1
        elif cats and cat.casefold() not in cats:
            excluded["category"] += 1
        elif flt.min_size is not None and f.size < flt.min_size:
            excluded["min_size"] += 1
        elif flt.max_size is not None and f.size > flt.max_size:
            excluded["max_size"] += 1
        else:
            files.append(EligibleFile(f.path, f.size, lang, cat, f.version))
    missing = sorted(paths - {f.path for f in inv.files})
    warnings = [f"paths not in inventory (excluded by safety policy or absent): {missing[:10]}"] if missing else []
    return FilterResult(files, len(inv.files), not inv.truncated, dict(sorted(excluded.items())), errors, warnings)
