"""Node 6 - Retrieval Engine: the code that answers the task, ranked and deduplicated, plus what is missing.

Candidates: target definitions and their uses (structural engine), semantic matches for the task's queries
(semantic_retrieval, incremental index), text hits widened to their enclosing definition (code_search),
source of traced callers/callees (codebase_memory) and graph neighbours' files (knowledge_graph).
Ranking: source weight + overlap with the task's terms + relevance of the file. Overlapping ranges of a file
are merged. Needs are emitted for targets without evidence so the graph can route back to an engine.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from code_search import search as text_search
from codebase_memory import CodebaseMemory
from nodes.common import NodeRun, enclosing, excerpt, in_scope, terms_score
from semantic_retrieval import SemanticIndex
from state import EvidenceItem, Need, RetrievalResult, ScoutState, TextHit

WEIGHT = {"definition": 1.0, "reference": 0.75, "code": 0.55, "relationship": 0.5}
MAX_USES_PER_TARGET = 8


def _id(kind: str, path: str | None, start: int | None, extra: str = "") -> str:
    return "E" + hashlib.sha1(f"{kind}|{path}|{start}|{extra}".encode()).hexdigest()[:8]


def _item(root, kind, claim, path, start, end, sources, score, symbol=None, max_lines=60) -> EvidenceItem:
    return EvidenceItem(id=_id(kind, path, start, symbol or claim[:40]), kind=kind, claim=claim, path=path,
                        start_line=start, end_line=min(end, start + max_lines - 1), symbol=symbol,
                        snippet=excerpt(root, path, start, end, max_lines), sources=sources, score=score)


def _relative(root: str, path: str) -> str:
    p = Path(path)
    try:
        return p.resolve().relative_to(Path(root).resolve()).as_posix() if p.is_absolute() else p.as_posix()
    except ValueError:
        return p.as_posix()


def _merge(items: list[EvidenceItem]) -> list[EvidenceItem]:
    """One item per overlapping range of a file: the best-scored, with every source that found it."""
    out: list[EvidenceItem] = []
    for it in sorted(items, key=lambda i: -i.score):
        dup = next((o for o in out if o.path == it.path and o.start_line and it.start_line
                    and not (it.end_line < o.start_line or it.start_line > o.end_line)
                    # a method inside a class is its own definition, not a duplicate of the class
                    and not ("definition" in (o.kind, it.kind) and o.symbol != it.symbol)), None)
        if dup:
            dup.sources = list(dict.fromkeys(dup.sources + it.sources))
            dup.score = round(dup.score + 0.05, 3)  # found by several routes
        else:
            out.append(it)
    return out


def retrieval_engine(state: ScoutState) -> dict:
    run = NodeRun("retrieval_engine")
    root, task, plan, cfg = state["root"], state["task"], state["plan"], state["config"]
    disc, struct, know = state.get("discovery"), state.get("structural"), state.get("knowledge")
    terms = list(dict.fromkeys(task.symbols + task.keywords))
    file_score = {f.path: f.score for f in (disc.relevant_files if disc else [])}
    top = max(file_score.values(), default=1.0) or 1.0
    defs = struct.definitions if struct else []
    cands: list[EvidenceItem] = []

    # 1. definitions of the targets, and definitions in relevant files whose names carry task terms
    targets = task.symbols[:cfg.max_target_symbols]
    for d in defs:
        qual = f"{d.container}.{d.name}" if d.container else d.name
        if d.name in targets or qual in targets:
            cands.append(_item(root, "definition", f"{d.kind} {qual} is defined in {d.path}:{d.start_line}-{d.end_line}",
                               d.path, d.start_line, d.end_line, [d.source], WEIGHT["definition"], symbol=qual))
        elif d.path in file_score and terms_score(d.name, task.keywords) > 0:
            cands.append(_item(root, "definition", f"{d.kind} {qual} in a relevant file matches the task's terms",
                               d.path, d.start_line, d.end_line, [d.source], WEIGHT["definition"] * 0.6, symbol=qual))

    # 2. uses of the targets: the enclosing definition is the context
    per_target: dict[str, int] = {}
    for ref in (struct.references if struct else []):
        if per_target.get(ref.dst, 0) >= MAX_USES_PER_TARGET:
            continue
        per_target[ref.dst] = per_target.get(ref.dst, 0) + 1
        enc = enclosing(defs, ref.path, ref.line)
        start, end = (enc.start_line, enc.end_line) if enc and enc.end_line - enc.start_line < 60 else \
            (max(1, ref.line - 3), ref.line + 3)
        cands.append(_item(root, "reference", f"{ref.src} {ref.kind} {ref.dst} at {ref.path}:{ref.line}",
                           ref.path, start, end, [ref.source], WEIGHT["reference"], symbol=ref.dst))

    # 3. semantic matches for the task's queries
    if plan.uses("retrieval", "semantic_retrieval"):
        idx = run.call("semantic_retrieval", SemanticIndex, root)
        if idx:
            try:
                stats = run.call("semantic_retrieval", idx.index)
                if stats is not None:
                    for q in (task.search_queries or [task.objective])[:4]:
                        for h in run.call("semantic_retrieval", idx.search, q, limit=6) or []:
                            cands.append(EvidenceItem(
                                id=_id("code", h.path, h.start_line, q), kind="code", path=h.path,
                                claim=f"semantically related to: {q}", start_line=h.start_line, end_line=h.end_line,
                                snippet=h.text, symbol=(h.symbol.split(",")[0] or None), sources=["semantic_retrieval"],
                                score=round(WEIGHT["code"] + h.score * 0.5, 3)))
            finally:
                idx.close()

    # 4. text hits, widened to the enclosing definition when it is known
    hits = list(disc.text_hits if disc else [])
    for t in [t for t in terms if not any(h.term == t for h in hits)][:5]:  # terms discovery did not search
        res = run.call("code_search", text_search, root, t, literal=True, max_results=20, max_per_file=2)
        hits += [TextHit(path=m.path, line=m.line, text=m.text[:200], term=t) for m in (res.matches if res else [])]
    for h in hits[:60]:
        enc = enclosing(defs, h.path, h.line)
        start, end = (enc.start_line, enc.end_line) if enc and enc.end_line - enc.start_line < 60 else \
            (max(1, h.line - 3), h.line + 3)
        cands.append(_item(root, "code", f"'{h.term}' occurs at {h.path}:{h.line}", h.path, start, end,
                           ["code_search"], WEIGHT["code"] * 0.8))

    # 5. source of callers/callees traced in the persistent call graph
    if plan.uses("retrieval", "codebase_memory") and know and know.memory_project:
        traced = [r for r in know.relationships if r.source == "codebase_memory"][:8]
        if traced:
            mem = run.call("codebase_memory", CodebaseMemory)
            if mem:
                try:
                    for rel in traced:
                        qn = rel.src if rel.dst in targets or rel.dst.rpartition(".")[2] in targets else rel.dst
                        sn = run.call("codebase_memory", mem.snippet, know.memory_project, qn, max_lines=40)
                        if sn and sn.get("file_path") and sn.get("start_line"):
                            path = _relative(root, str(sn["file_path"]))
                            cands.append(_item(root, "relationship", f"{rel.src} calls {rel.dst}", path,
                                               int(sn["start_line"]), int(sn.get("end_line") or sn["start_line"]),
                                               ["codebase_memory"], WEIGHT["relationship"], symbol=qn.rpartition(".")[2]))
                finally:
                    mem.close()

    # 6. knowledge-graph neighbours: the files they live in, at the related symbol
    if plan.uses("retrieval", "knowledge_graph") and know:
        for rel in [r for r in know.relationships if r.source == "knowledge_graph" and r.path][:10]:
            other = rel.src if rel.dst.rstrip("()") in targets else rel.dst
            name = other.strip(".").rstrip("()")
            d = next((d for d in defs if d.path == rel.path and d.name == name), None)
            if d:
                cands.append(_item(root, "relationship", f"{rel.src} {rel.kind} {rel.dst}", d.path, d.start_line,
                                   d.end_line, ["knowledge_graph"], WEIGHT["relationship"], symbol=name))

    # rank: source weight + task-term overlap + file relevance
    for c in cands:
        c.score = round(c.score + 0.4 * terms_score(f"{c.path}\n{c.snippet or ''}", terms)
                        + 0.3 * (file_score.get(c.path, 0.0) / top)
                        + (0.1 if task.scope and in_scope(c.path or "", task.scope) else 0.0), 3)
    items = [c for c in _merge(cands) if c.snippet and c.snippet.strip()][:cfg.max_evidence]

    needs: list[Need] = []
    unresolved = [t for t in targets if struct and not struct.resolved.get(t, False)
                  and not any(i.symbol and t in i.symbol for i in items)]
    if unresolved and "structural" in plan.engines:
        needs.append(Need(engine="structural", reason="no definition found for these symbols", targets=unresolved))
    rels_wanted = set(task.task_types) & {"trace_execution", "understand_dependencies"}
    have_rels = bool((struct and struct.references) or (know and know.relationships))
    if rels_wanted and targets and not have_rels and "knowledge" in plan.engines:
        needs.append(Need(engine="knowledge", reason="no relationships found for the targets", targets=targets))
    if not items:
        words = [w for q in task.search_queries for w in q.split() if len(w) > 4][:6]
        needs.append(Need(engine="discovery", reason="no relevant code retrieved", targets=task.keywords[:4] + words))
    result = RetrievalResult(items=items, queries=task.search_queries, needs=needs)
    return run.update(f"{len(cands)} candidates -> {len(items)} items; needs: {[n.engine for n in needs]}",
                      retrieval=result)
