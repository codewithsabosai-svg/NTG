"""Directory discovery over the inventory (no filesystem access)."""
from __future__ import annotations

from collections import Counter

from .schemas import DirectoryReport, Evidence, Inventory, Limits

ROLES = {
    "src": "source", "lib": "source", "app": "application", "apps": "projects_container",
    "packages": "projects_container", "services": "projects_container", "modules": "projects_container",
    "libs": "projects_container", "crates": "projects_container", "plugins": "projects_container",
    "cmd": "entrypoints", "internal": "source", "pkg": "source", "test": "tests", "tests": "tests",
    "__tests__": "tests", "spec": "tests", "docs": "documentation", "doc": "documentation",
    "examples": "examples", "scripts": "tooling", "tools": "tooling", "config": "configuration",
    "configs": "configuration", ".github": "ci", ".circleci": "ci", "deploy": "deployment",
    "infra": "infrastructure", "migrations": "database", "public": "static_assets",
    "static": "static_assets", "assets": "static_assets", "vendor": "vendored_dependencies",
}


def discover_directories(inv: Inventory, limits: Limits) -> DirectoryReport:
    counts: Counter[str] = Counter()
    for f in inv.files:
        parts = f.path.split("/")[:-1]
        counts["."] += 1
        for i in range(1, len(parts) + 1):
            counts["/".join(parts[:i])] += 1
    for d in inv.dirs:
        counts.setdefault(d, 0)

    children: dict[str, list[str]] = {}
    for d in inv.dirs:
        parent = d.rsplit("/", 1)[0] if "/" in d else "."
        children.setdefault(parent, []).append(d)

    def tree(node: str, depth: int) -> dict:
        t = {"files": counts[node]}
        kids = children.get(node, [])
        shown = kids[:limits.compact_list_limit] if depth < limits.hierarchy_depth else []
        if shown:
            t["dirs"] = {k.rsplit("/", 1)[-1]: tree(k, depth + 1) for k in shown}
        if len(kids) > len(shown):
            t["more_dirs"] = len(kids) - len(shown)
        return t

    significant = []
    for d in inv.dirs:
        role = ROLES.get(d.rsplit("/", 1)[-1].lower())
        if role:
            significant.append({"path": d, "role": role, "files": counts[d],
                                "evidence": [Evidence(d, "directory_name", f"conventional '{role}' directory")]})

    containers = []
    for d in inv.dirs:
        kids = [k for k in children.get(d, []) if counts[k] > 0]
        if ROLES.get(d.rsplit("/", 1)[-1].lower()) == "projects_container" and len(kids) >= 2:
            containers.append({"path": d, "children": [k.rsplit("/", 1)[-1] for k in kids],
                               "evidence": [Evidence(d, "directory_layout",
                                                     f"{len(kids)} non-empty subdirectories under container dir")]})

    return DirectoryReport(tree=tree(".", 0), significant=significant, container_dirs=containers,
                           file_counts=dict(sorted(counts.items())))
