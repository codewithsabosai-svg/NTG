"""Node 5 - Knowledge Engine: relationships and architecture from persistent repository knowledge.

- codebase_memory: an existing index is reused (refreshed only when files changed since the last run);
  callers and callees of the targets come from its call graph, plus its architecture overview.
- knowledge_graph + metadata_storage: if an earlier run persisted the graph and no file changed, its file
  dependencies are read from the metadata database instead of rebuilding; otherwise the graph is built and
  persisted for the next run.
- graph_algorithms on the file dependency graph: central files, cycles, directory coupling, and what depends
  on the relevant files.
"""
from __future__ import annotations

from pathlib import PurePosixPath

import graph_algorithms as ga
from codebase_memory import CodebaseMemory, CodebaseMemoryError
from knowledge_graph import GraphError, build_graph
from metadata_storage import MetadataStore, ingest_knowledge_graph
from nodes.common import NodeRun
from state import KnowledgeResult, Relationship, ScoutState


def _changed(disc) -> bool:
    ch = disc.changes_since_last_run if disc else None
    return bool(ch and (ch["added"] or ch["modified"] or ch["removed"] or ch["renamed"]))


def _trace(run: NodeRun, mem: CodebaseMemory, project: str, target: str) -> list[Relationship]:
    name = target.rpartition(".")[2]
    try:
        tr = mem.trace(project, name, direction="both", depth=2)
    except CodebaseMemoryError as e:  # ambiguous name: trace the candidates in the target's container
        cands = [s.get("qualified_name") for s in (e.suggestions or []) if s.get("qualified_name")]
        container = target.rpartition(".")[0]
        cands = [c for c in cands if not container or container in c][:2]
        if not cands:
            run.warn(f"codebase_memory: cannot trace {target}: {str(e)[:150]}")
            return []
        out = []
        for qn in cands:
            out += _rows(run.call("codebase_memory", mem.trace, project, qn, direction="both", depth=2) or {}, target,
                         project)
        return out
    return _rows(tr, target, project)


def _rows(tr: dict, target: str, project: str) -> list[Relationship]:
    out = []
    for key, kind in (("callers", "in"), ("callees", "out")):
        block = tr.get(key) or {}
        for row in (block.get("rows", []) if isinstance(block, dict) else block)[:40]:
            qn = row.get("qn") or ""
            if not qn.startswith(project + "."):  # builtins and libraries: not code of this repository
                continue
            other = qn.removeprefix(project + ".")
            src, dst = (other, target) if kind == "in" else (target, other)
            out.append(Relationship(src=src, dst=dst, kind="calls", source="codebase_memory",
                                    confidence=f"hop {row.get('hop', 1)}"))
    return out


def knowledge_engine(state: ScoutState) -> dict:
    run = NodeRun("knowledge_engine")
    root, task, plan = state["root"], state["task"], state["plan"]
    disc, struct = state.get("discovery"), state.get("structural")
    revisit = bool(state.get("revisiting") and state.get("knowledge"))
    r = state["knowledge"] if revisit else KnowledgeResult()
    extra = [t for n in state.get("pending", []) if n.engine == "knowledge" for t in n.targets]
    targets = list(dict.fromkeys(extra if revisit else task.symbols[:state["config"].max_target_symbols]))
    relevant = [f.path for f in (disc.relevant_files if disc else [])][:10]
    architecture_wanted = "investigate_architecture" in task.task_types

    if plan.uses("knowledge", "codebase_memory"):
        mem = run.call("codebase_memory", CodebaseMemory)
        if mem:
            try:
                project = r.memory_project or run.call("codebase_memory", mem.project_for, root)
                if project is None:
                    res = run.call("codebase_memory", mem.index, root)
                    project = res.get("project") if res else None
                    if project:
                        r.reused.append("codebase_memory: indexed now (reused by later runs)")
                elif not revisit and _changed(disc):
                    run.call("codebase_memory", mem.index, root)
                    r.reused.append("codebase_memory: index refreshed (files changed)")
                elif not revisit:
                    r.reused.append("codebase_memory: existing index reused")
                r.memory_project = project
                if project:
                    for t in targets:
                        r.relationships += _trace(run, mem, project, t)
                    if architecture_wanted and not revisit:
                        arch = run.call("codebase_memory", mem.architecture, project)
                        if arch:
                            r.metrics["memory_overview"] = {k: arch[k] for k in list(arch)[:8]}
            finally:
                mem.close()

    if plan.uses("knowledge", "knowledge_graph") and not (revisit and "file_graph" in r.metrics):
        store = run.call("metadata_storage", MetadataStore, root) if plan.uses("knowledge", "metadata_storage") else None
        file_deps, kg = None, None
        try:
            if store:
                st = store.state("graphify").get("graphify")
                if st and st["current"] and not st["stale"] and not _changed(disc):
                    file_deps = run.call("metadata_storage", store.file_dependencies)
                    if file_deps is not None:
                        r.reused.append(f"knowledge graph: {st['current']} files reused from metadata_storage")
            if file_deps is None:
                kg = run.call("knowledge_graph", build_graph, root)
                if kg and store:
                    store.scan()
                    counts = run.call("metadata_storage", ingest_knowledge_graph, store, kg)
                    if counts:
                        r.reused.append(f"knowledge graph built and persisted ({counts['symbols']} symbols)")
            if kg:
                fg = ga.collapse(ga.filter_relations(kg.graph), ga.by_file)
                r.architecture = [{**m, "files": m["files"][:12]} for m in kg.architecture(top_members=6)[:10]]
                for t in targets:
                    for hit in (run.call("knowledge_graph", kg.find, t.rpartition(".")[2], limit=3) or [])[:2]:
                        try:
                            nb = kg.neighbors(hit["id"])
                        except GraphError:
                            continue
                        for e in nb["outgoing"][:15]:
                            r.relationships.append(Relationship(src=hit["label"], dst=e["node"], kind=e["relation"],
                                                                path=e["file"], source="knowledge_graph",
                                                                confidence=e["confidence"]))
                        for e in nb["incoming"][:15]:
                            r.relationships.append(Relationship(src=e["node"], dst=hit["label"], kind=e["relation"],
                                                                path=e["file"], source="knowledge_graph",
                                                                confidence=e["confidence"]))
            elif file_deps is not None:
                fg = ga.from_mapping(file_deps)
            else:
                fg = None
        finally:
            if store:
                store.close()

        if fg is not None and fg.number_of_nodes():
            r.metrics["file_graph"] = {"files": fg.number_of_nodes(), "dependencies": fg.number_of_edges()}
            r.metrics["central_files"] = run.call("graph_algorithms", ga.centrality, fg, 10) or []
            cyc = run.call("graph_algorithms", ga.cycles, fg, max_length=5, limit=20)
            if cyc:
                r.metrics["cycles"] = cyc["cycles"][:8]
                r.metrics["cyclic_groups"] = [len(c) for c in cyc["components"][:8]]
            group = lambda f: "/".join(PurePosixPath(f).parts[:2]) if "/" in f else "."  # noqa: E731
            r.metrics["coupling"] = (run.call("graph_algorithms", ga.coupling, fg, group) or [])[:12]
            if not r.architecture:  # reused graph: modules = folders with their coupling
                r.architecture = [{"module": c["group"], "files": c["nodes"], "afferent": c["afferent"],
                                   "efferent": c["efferent"], "instability": c["instability"]}
                                  for c in r.metrics["coupling"]]
            impact = {}
            for f in relevant:
                if f in fg:
                    deps = run.call("graph_algorithms", ga.dependents, fg, f, depth=3) or {}
                    impact[f] = {"dependents": len(deps), "nearest": sorted(deps, key=deps.get)[:5]}
                    for d in list(fg.successors(f))[:8]:
                        r.relationships.append(Relationship(src=f, dst=d, kind="depends_on", path=f,
                                                            source="graph_algorithms"))
                    for d in list(fg.predecessors(f))[:8]:
                        r.relationships.append(Relationship(src=d, dst=f, kind="depends_on", path=d,
                                                            source="graph_algorithms"))
            r.metrics["impact"] = impact

    uniq = {(x.src, x.dst, x.kind, x.path): x for x in r.relationships}
    r.relationships = list(uniq.values())
    return run.update(f"{len(r.relationships)} relationships; {len(r.architecture)} modules; "
                      f"reused: {'; '.join(r.reused) or 'nothing'}", knowledge=r)
