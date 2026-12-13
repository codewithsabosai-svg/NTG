"""Merge discovery outputs into an internal (full) and compact (LLM-facing) repository context."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, is_dataclass
from typing import Any

from .schemas import Evidence, ScoutState

CONTEXT_VERSION = "1"


def to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    return obj


def _evidence_index(*sources) -> list[Evidence]:
    seen: set[Evidence] = set()

    def walk(x):
        if isinstance(x, Evidence):
            seen.add(x)
        elif is_dataclass(x):
            for v in vars(x).values():
                walk(v)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for s in sources:
        walk(s)
    return sorted(seen, key=lambda e: (e.path, e.method, e.detail))


def _structure(manifests, directories) -> dict:
    if manifests is None:
        return {"type": "unknown", "reason": "manifest discovery unavailable"}
    roots = [r["path"] for r in manifests.project_roots]
    if manifests.workspaces:
        return {"type": "monorepo", "reason": "workspace definition found",
                "workspaces": [w["manifest"] for w in manifests.workspaces]}
    nested = [r for r in roots if r != "."]
    containers = [c["path"] for c in (directories.container_dirs if directories else [])]
    if len(roots) > 1 and any(r.startswith(c + "/") for r in nested for c in containers):
        return {"type": "monorepo", "reason": "multiple project roots under container directories"}
    if len(roots) > 1:
        return {"type": "multi_project", "reason": f"{len(roots)} project roots", "nested_roots": nested}
    if len(roots) == 1:
        return {"type": "single_project", "reason": f"one project root at {roots[0]}"}
    return {"type": "no_manifest", "reason": "no dependency/build manifests found"}


def consolidate(state: ScoutState) -> dict[str, Any]:
    mission, inv = state.get("mission"), state.get("inventory")
    dirs, langs, mans = state.get("directories"), state.get("languages"), state.get("manifests")
    limits = state["limits"]
    n = limits.compact_list_limit
    warnings, errors = list(state.get("warnings", [])), list(state.get("errors", []))

    skipped = Counter(s.reason for s in inv.skipped) if inv else Counter()
    limitations = []
    if inv and inv.truncated:
        limitations.append(f"inventory truncated: {inv.truncation_reason}")
    if skipped:
        limitations.append("excluded from inventory: " + ", ".join(f"{k}={v}" for k, v in sorted(skipped.items())))
    if langs and langs.unknown:
        limitations.append(f"{sum(langs.unknown.values())} files of unknown type")
    failed = [m.path for m in mans.manifests if m.parse_error] if mans else []
    if failed:
        limitations.append(f"{len(failed)} manifests could not be parsed")
    for node in ("inventory", "directories", "languages", "manifests"):
        if mission and mission.valid and state.get(node) is None:
            limitations.append(f"{node} unavailable (node failed)")

    coverage = {
        "files_inventoried": len(inv.files) if inv else 0,
        "dirs_inventoried": len(inv.dirs) if inv else 0,
        "bytes_inventoried": sum(f.size for f in inv.files) if inv else 0,
        "skipped_by_reason": dict(sorted(skipped.items())),
        "truncated": inv.truncated if inv else None,
        "files_content_sniffed": langs.sniffed_files if langs else 0,
        "manifests_found": len(mans.manifests) if mans else 0,
        "manifests_parse_failed": len(failed),
    }
    evidence = _evidence_index(dirs, langs, mans)
    structure = _structure(mans, dirs)
    repo_meta = {"root": inv.root, "is_git": inv.is_git, "git": inv.git} if inv else None
    inv_ref = {"fingerprint": inv.fingerprint, "files": len(inv.files), "dirs": len(inv.dirs),
               "elapsed_seconds": inv.elapsed_seconds} if inv else None

    internal = {
        "version": CONTEXT_VERSION, "mission": mission, "repository": repo_meta, "inventory_ref": inv_ref,
        "inventory": inv, "directories": dirs, "languages": langs, "manifests": mans, "structure": structure,
        "evidence": evidence, "coverage": coverage, "limitations": limitations, "warnings": warnings,
        "errors": errors, "node_timings": state.get("node_timings", {}),
    }

    def cap(xs):
        return xs[:n] + ([f"... {len(xs) - n} more"] if len(xs) > n else [])

    compact = {
        "version": CONTEXT_VERSION,
        "mission": {"id": mission.mission_id, "objective": mission.objective} if mission else None,
        "repository": {"is_git": inv.is_git, "branch": inv.git.get("branch"), "head": inv.git.get("head"),
                       "inventory_fingerprint": inv.fingerprint} if inv else None,
        "structure": structure,
        "languages": {
            "primary": langs.primary, "secondary": langs.secondary,
            "distribution": {s.language: s.share for s in langs.stats if s.kind == "programming"},
            "other": cap(sorted({f"{s.language} ({s.kind})" for s in langs.stats if s.kind != "programming"})),
        } if langs else None,
        "ecosystems": mans.ecosystems if mans else None,
        "frameworks_inferred": [f["name"] for f in mans.frameworks] if mans else None,
        "project_roots": cap([{"path": r["path"], "ecosystems": r["ecosystems"], "names": r["names"]}
                              for r in mans.project_roots]) if mans else None,
        "significant_dirs": cap([f"{d['path']} ({d['role']}, {d['files']} files)" for d in dirs.significant])
        if dirs else None,
        "tree": dirs.tree if dirs else None,
        "coverage": coverage,
        "limitations": limitations,
        "errors": [f"{e['node']}: {e['error']}" for e in errors],
    }
    return {"internal": to_jsonable(internal), "compact": to_jsonable(compact)}
