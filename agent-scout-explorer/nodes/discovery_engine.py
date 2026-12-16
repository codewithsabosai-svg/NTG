"""Node 3 - Discovery Engine: repository shape, languages, frameworks, entry points, relevant files.

First run: inventory (repository_discovery), language breakdown (language_detection), frameworks
(framework_detection), relevant files ranked by symbol/keyword hits (code_search), history (git_intelligence)
and changes since the previous exploration (metadata_storage + incremental_indexing), as the plan selects.
Revisit (a Need from retrieval or validation): only the requested targets are searched, and the results
are merged into the existing DiscoveryResult.
"""
from __future__ import annotations

import json
import math
import tomllib
from collections import Counter, defaultdict
from dataclasses import asdict
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath

from code_search import search as text_search
from framework_detection import MANIFESTS, detect_frameworks
from git_intelligence import GitIntelligence
from incremental_indexing import IncrementalIndexer
from language_detection import language_breakdown
from metadata_storage import MetadataStore
from nodes.common import NodeRun, in_scope
from repository_discovery import VENDORED_DIRS, discover
from state import DiscoveryResult, FileRef, ScoutState, TextHit

_ENTRY_STEMS = {"main", "index", "app", "server", "cli", "__main__", "manage", "program", "wsgi", "asgi", "run"}


def _entry_points(root: Path, files: list[str], manifests: list[str]) -> list[str]:
    """Entry points declared by manifests, then conventionally named files near the top of the tree."""
    out: list[str] = []
    for m in manifests:
        p, base = root / m, PurePosixPath(m).parent
        try:
            if m.endswith("package.json"):
                data = json.loads(p.read_text(encoding="utf-8"))
                bins = data.get("bin")
                cands = [data.get("main"), data.get("module")] + (list(bins.values()) if isinstance(bins, dict) else [bins])
                out += [str(base / c.lstrip("./")) for c in cands if isinstance(c, str)]
            elif m.endswith("pyproject.toml"):
                data = tomllib.loads(p.read_text(encoding="utf-8"))
                for target in (data.get("project", {}).get("scripts") or {}).values():
                    out.append(f"{m} [script] {target}")
            elif m.endswith("Cargo.toml"):
                data = tomllib.loads(p.read_text(encoding="utf-8"))
                out += [str(base / b["path"]) for b in data.get("bin", []) if isinstance(b, dict) and b.get("path")]
        except (OSError, ValueError, TypeError):
            continue
    out += [f for f in files if f.count("/") <= 3 and PurePosixPath(f).stem.lower() in _ENTRY_STEMS
            and PurePosixPath(f).suffix not in (".md", ".json", ".html", ".css", ".txt", "")]
    return list(dict.fromkeys(o.replace("\\", "/") for o in out))[:25]


def _rank(run: NodeRun, root: str, terms: list[tuple[str, str]], scope: list[str], files: list[str],
          hints: list[str]) -> tuple[dict[str, FileRef], list[TextHit]]:
    """Score files by hits of each (term, kind) - kind "symbol" (whole word, exact case) or "keyword"."""
    score: dict[str, float] = defaultdict(float)
    why: dict[str, list[str]] = defaultdict(list)
    hits: list[TextHit] = []
    for h in hints:
        score[h] += 10
        why[h].append("named in the request")
    for term, kind in terms:
        res = run.call("code_search", text_search, root, term, literal=True, word=kind == "symbol",
                       case="sensitive" if kind == "symbol" else "insensitive", max_results=400, max_per_file=20)
        if res is None:
            continue
        per_file = Counter(m.path for m in res.matches)
        weight = 3.0 if kind == "symbol" else 1.0
        for path, n in per_file.items():
            score[path] += weight * (1 + math.log1p(n)) * (1.5 if scope and in_scope(path, scope) else 1.0)
            why[path].append(f"{kind} '{term}' x{n}")
        seen: Counter = Counter()
        for m in res.matches:
            if seen[m.path] < 2:
                seen[m.path] += 1
                hits.append(TextHit(path=m.path, line=m.line, text=m.text.strip()[:200], term=term))
        low = term.lower()
        for f in files:  # the term in a file or folder name
            if low in f.lower() and in_scope(f, scope):
                score[f] += 1.5 * weight
                why[f].append(f"'{term}' in path")
    refs = {p: FileRef(path=p, score=round(s, 2), reasons=why[p]) for p, s in score.items()}
    return refs, hits


def discovery_engine(state: ScoutState) -> dict:
    run = NodeRun("discovery_engine")
    root, task, plan, cfg = state["root"], state["task"], state["plan"], state["config"]
    revisit = state.get("revisiting") and state.get("discovery") is not None
    targets = [t for n in state.get("pending", []) if n.engine == "discovery" for t in n.targets]

    if revisit:  # search only what was asked for, merge into what we have
        prev = state["discovery"]
        files = [f.path for f in prev.relevant_files]
        refs, hits = _rank(run, root, [(t, "keyword") for t in targets], task.scope, files, [])
        merged = {f.path: f for f in prev.relevant_files}
        for p, r in refs.items():
            if p in merged:
                merged[p].score += r.score
                merged[p].reasons += r.reasons
            else:
                merged[p] = r
        prev.relevant_files = sorted(merged.values(), key=lambda f: -f.score)[:cfg.max_relevant_files]
        prev.text_hits += hits
        return run.update(f"revisit for {targets}: {len(refs)} files matched", discovery=prev)

    files = run.call("repository_discovery", discover, root, kind="file", exclude=VENDORED_DIRS, hidden=True) or []
    result = DiscoveryResult(file_count=len(files))
    result.directories = dict(Counter(f.split("/")[0] if "/" in f else "." for f in files).most_common(40))
    langs = run.call("language_detection", language_breakdown, root)
    result.languages = [asdict(l) for l in (langs or [])][:15]
    if plan.uses("discovery", "framework_detection"):
        rep = run.call("framework_detection", detect_frameworks, root)
        if rep:
            result.frameworks = [{"name": d.name, "category": d.category, "language": d.language,
                                  "confidence": d.confidence, "evidence": [asdict(e) for e in d.evidence[:4]]}
                                 for d in rep.frameworks]
    result.manifests = [f for f in files if any(fnmatch(PurePosixPath(f).name, m) for m in MANIFESTS)][:40]
    result.entry_points = _entry_points(Path(root), files, result.manifests)

    terms = [(s, "symbol") for s in task.symbols] + [(k, "keyword") for k in task.keywords if k not in task.symbols]
    refs, hits = (_rank(run, root, terms, task.scope, files, task.file_hints)
                  if plan.uses("discovery", "code_search") or task.file_hints else ({}, []))
    result.relevant_files = sorted(refs.values(), key=lambda f: -f.score)[:cfg.max_relevant_files]
    result.text_hits = hits[:200]

    if plan.uses("discovery", "git_intelligence"):
        gi = run.call("git_intelligence", GitIntelligence, root)
        if gi:
            result.git = run.call("git_intelligence", gi.summary)
            scope = task.scope[0] if len(task.scope) == 1 else None
            commits = run.call("git_intelligence", gi.commits, path=scope, max_count=10) or []
            for f in result.relevant_files[:3]:
                commits += run.call("git_intelligence", gi.file_history, f.path, max_count=5) or []
            seen = set()
            for c in commits:
                if c.sha not in seen:
                    seen.add(c.sha)
                    result.recent_commits.append({"sha": c.sha, "short": c.short, "author": c.author, "date": c.date,
                                                  "summary": c.summary, "files": [f.path for f in c.files][:20]})

    if plan.uses("discovery", "metadata_storage"):
        store = run.call("metadata_storage", MetadataStore, root)
        if store:
            try:
                ch = run.call("incremental_indexing", IncrementalIndexer(store).detect)
                if ch is not None:
                    result.changes_since_last_run = {"added": len(ch.added), "modified": ch.modified[:50],
                                                     "removed": ch.removed[:50], "renamed": ch.renamed[:50],
                                                     "unchanged": ch.unchanged}
            finally:
                store.close()
    langs_txt = ", ".join(l["language"] for l in result.languages[:3])
    return run.update(f"{len(files)} files ({langs_txt}); {len(result.relevant_files)} relevant; "
                      f"{len(result.frameworks)} frameworks", discovery=result)
