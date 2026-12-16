"""Dependency traversal and relationship analysis on code graphs, with NetworkX.

Convention: a directed edge u -> v means "u depends on v" (u imports / calls / inherits v), optionally with a
`relation` attribute, as in knowledge_graph (graphify) graphs. Any nx.DiGraph works; from_mapping builds one
from {node: [dependencies]} such as KnowledgeGraph.module_dependencies().

Results are plain dicts and lists (JSON-ready). Algorithms that explode on large graphs are bounded:
cycle listing by length and count, betweenness by sampling (seeded, so results are repeatable).
Usage: python graph_algorithms.py ROOT [--level file|directory] [--json]   (builds the graph via knowledge_graph)
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import PurePosixPath
from typing import Callable, Hashable, Iterable, Mapping

import networkx as nx

# Relations in graphify graphs that mean "depends on"; structural ones (contains, method, defines,
# rationale_for, cites) describe nesting or documentation, not dependency.
DEPENDENCY_RELATIONS = frozenset({"imports", "imports_from", "re_exports", "calls", "indirect_call", "references",
                                  "uses", "inherits", "extends", "implements", "mixes_in", "embeds"})


# ---------- building graphs ----------
def from_mapping(deps: Mapping[Hashable, Iterable[Hashable]], relation: str = "depends_on") -> nx.DiGraph:
    """{node: [dependencies]} -> DiGraph; nodes that only appear as dependencies are added too."""
    g = nx.DiGraph()
    for u, vs in deps.items():
        g.add_node(u)
        g.add_edges_from((u, v, {"relation": relation}) for v in vs)
    return g


def filter_relations(g: nx.DiGraph, relations: Iterable[str] = DEPENDENCY_RELATIONS) -> nx.DiGraph:
    """Subgraph keeping only edges whose `relation` is in relations (all nodes kept)."""
    keep = set(relations)
    h = nx.DiGraph()
    h.add_nodes_from(g.nodes(data=True))
    h.add_edges_from((u, v, d) for u, v, d in g.edges(data=True) if d.get("relation") in keep)
    return h


def collapse(g: nx.DiGraph, key: Callable[[Hashable, dict], Hashable | None]) -> nx.DiGraph:
    """Group nodes (e.g. functions into their file, files into their directory). key(node, attrs) returns the
    group or None to drop the node. Edges between groups get weight = number of underlying edges; edges
    inside a group are dropped."""
    group = {n: key(n, d) for n, d in g.nodes(data=True)}
    h = nx.DiGraph()
    h.add_nodes_from({k for k in group.values() if k is not None})
    for u, v in g.edges():
        a, b = group.get(u), group.get(v)
        if a is None or b is None or a == b:
            continue
        h.add_edge(a, b, weight=h.edges[a, b]["weight"] + 1 if h.has_edge(a, b) else 1)
    return h


# graphify file_type values that are not code: Markdown links between docs ("document") would add fake
# cycles; external packages ("concept", e.g. ref_vitest) are anchored to the package.json declaring them,
# which would turn one manifest into the most "depended-on file" of a repository.
_NOT_CODE = frozenset({"document", "concept"})


def by_file(n, d) -> str | None:
    """collapse() key for graphify graphs: the node's source file. Documents, external packages and nodes
    without a file are dropped."""
    return d.get("source_file") or None if d.get("file_type") not in _NOT_CODE else None


def by_directory(n, d) -> str | None:
    """collapse() key: the source file's directory ("." for the root), with by_file's exclusions."""
    f = by_file(n, d)
    return str(PurePosixPath(f).parent) if f else None


# ---------- traversal ----------
def dependencies(g: nx.DiGraph, node: Hashable, depth: int | None = None) -> dict[Hashable, int]:
    """Everything node depends on, transitively: {dependency: hops}, nearest first."""
    _need(g, node)
    return {n: d for n, d in nx.single_source_shortest_path_length(g, node, cutoff=depth).items() if n != node}


def dependents(g: nx.DiGraph, node: Hashable, depth: int | None = None) -> dict[Hashable, int]:
    """Everything that depends on node, transitively: {dependent: hops}. The blast radius of changing node."""
    _need(g, node)
    return {n: d for n, d in nx.single_source_shortest_path_length(g.reverse(copy=False), node, cutoff=depth).items()
            if n != node}


def impact(g: nx.DiGraph, changed: Iterable[Hashable], depth: int | None = None) -> dict[Hashable, int]:
    """Union of dependents of several changed nodes: {affected: hops to the nearest change}."""
    changed = list(changed)
    for c in changed:
        _need(g, c)
    # weight=1 per edge: hops, not collapse()'s edge counts
    lengths = nx.multi_source_dijkstra_path_length(g.reverse(copy=False), set(changed), cutoff=depth,
                                                   weight=lambda u, v, d: 1)
    return {n: int(d) for n, d in sorted(lengths.items(), key=lambda kv: kv[1]) if n not in changed}


def dependency_path(g: nx.DiGraph, source: Hashable, target: Hashable) -> list[Hashable]:
    """Shortest chain source -> ... -> target along dependency edges; [] if source does not depend on target."""
    _need(g, source)
    _need(g, target)
    try:
        return nx.shortest_path(g, source, target)
    except nx.NetworkXNoPath:
        return []


def build_order(g: nx.DiGraph) -> list[list[Hashable]]:
    """Layers to build/load in order: layer 0 depends on nothing, each later layer only on earlier ones.
    Cycles (strongly connected components) are placed together in one layer."""
    cond = nx.condensation(g)
    layers = []
    for gen in nx.topological_generations(cond.reverse(copy=False)):  # reversed: dependencies first
        layers.append(sorted((n for c in gen for n in cond.nodes[c]["members"]), key=str))
    return layers


# ---------- relationship analysis ----------
def cycles(g: nx.DiGraph, max_length: int = 6, limit: int = 100) -> dict:
    """Circular dependencies. components: every strongly connected group of >1 node (or a self-loop), largest
    first; cycles: up to `limit` concrete cycles of at most max_length nodes, shortest first."""
    comps = [sorted(c, key=str) for c in nx.strongly_connected_components(g)
             if len(c) > 1 or g.has_edge(next(iter(c)), next(iter(c)))]
    comps.sort(key=len, reverse=True)
    found = list(itertools.islice(nx.simple_cycles(g, length_bound=max_length), limit))
    # networkx starts a cycle at any member: rotate to the smallest so output is repeatable (direction kept)
    found = [c[i:] + c[:i] for c in found for i in [min(range(len(c)), key=lambda j: str(c[j]))]]
    found.sort(key=lambda c: (len(c), [str(x) for x in c]))
    return {"components": comps, "cycles": found, "cycles_truncated": len(found) == limit}


def centrality(g: nx.DiGraph, top_n: int = 10, *, sample: int | None = 500, seed: int = 0) -> list[dict]:
    """Most central nodes: fan_in (dependents), fan_out (dependencies), pagerank (importance flowing along
    dependencies) and betweenness (how often a node sits on paths between others: a chokepoint).
    Betweenness samples `sample` source nodes on graphs larger than that (None = exact)."""
    if g.number_of_nodes() == 0:
        return []
    pr = nx.pagerank(g)
    k = sample if sample and g.number_of_nodes() > sample else None
    bt = nx.betweenness_centrality(g, k=k, seed=seed)
    rows = [{"node": n, "fan_in": g.in_degree(n), "fan_out": g.out_degree(n),
             "pagerank": round(pr[n], 6), "betweenness": round(bt[n], 6)} for n in g]
    rows.sort(key=lambda r: (-r["pagerank"], str(r["node"])))
    return rows[:top_n]


def coupling(g: nx.DiGraph, group: Callable[[Hashable], Hashable] | None = None) -> list[dict]:
    """Robert Martin's package metrics per group (default: per node). afferent (Ca) = outside groups that
    depend on it; efferent (Ce) = outside groups it depends on; instability = Ce / (Ca + Ce): 0 = stable
    (many depend on it, change it carefully), 1 = unstable (depends on others, nothing depends on it)."""
    group = group or (lambda n: n)
    ca, ce = defaultdict(set), defaultdict(set)
    members = defaultdict(int)
    for n in g:
        members[group(n)] += 1
    for u, v in g.edges():
        a, b = group(u), group(v)
        if a != b:
            ce[a].add(b)
            ca[b].add(a)
    rows = []
    for m in members:
        a, e = len(ca[m]), len(ce[m])
        rows.append({"group": m, "nodes": members[m], "afferent": a, "efferent": e,
                     "instability": round(e / (a + e), 3) if a + e else None})
    return sorted(rows, key=lambda r: (-(r["afferent"] + r["efferent"]), str(r["group"])))


def single_points_of_failure(g: nx.DiGraph) -> list[dict]:
    """Nodes whose removal splits the dependency structure (articulation points of the undirected view),
    with how many weakly connected pieces would result."""
    u = g.to_undirected(as_view=True)
    base = nx.number_connected_components(u)
    out = []
    for n in nx.articulation_points(u):
        h = nx.restricted_view(u, [n], [])
        out.append({"node": n, "pieces_after_removal": nx.number_connected_components(h) - base + 1})
    return sorted(out, key=lambda r: (-r["pieces_after_removal"], str(r["node"])))


def unused(g: nx.DiGraph, entry_points: Iterable[Hashable] = ()) -> list[Hashable]:
    """Nodes nothing depends on, excluding declared entry points (main modules, tests, public APIs).
    Candidates for dead code; dynamic loading and external callers are invisible here."""
    skip = set(entry_points)
    return sorted((n for n in g if g.in_degree(n) == 0 and n not in skip), key=str)


def redundant_dependencies(g: nx.DiGraph) -> list[tuple[Hashable, Hashable]]:
    """Direct edges also implied by a longer path (a->c when a->b->c exists): removable without changing what
    depends on what. Computed per acyclic condensation; edges inside cycles are never reported."""
    cond = nx.condensation(g)
    reduced = nx.transitive_reduction(cond)
    mapping = cond.graph["mapping"]
    out = [(u, v) for u, v in g.edges() if mapping[u] != mapping[v]
           and not reduced.has_edge(mapping[u], mapping[v])]
    return sorted(out, key=lambda e: (str(e[0]), str(e[1])))


def report(g: nx.DiGraph, top_n: int = 10) -> dict:
    """One-call overview for an agent."""
    cyc = cycles(g)
    return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
            "is_acyclic": nx.is_directed_acyclic_graph(g), "build_layers": len(build_order(g)),
            "cyclic_components": cyc["components"][:top_n], "shortest_cycles": cyc["cycles"][:top_n],
            "central": centrality(g, top_n), "coupling": coupling(g)[:top_n],
            "single_points_of_failure": single_points_of_failure(g)[:top_n],
            "redundant_dependencies": redundant_dependencies(g)[:top_n]}


def _need(g: nx.DiGraph, node: Hashable) -> None:
    if node not in g:
        raise KeyError(f"{node!r} is not in the graph")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Dependency analysis of a codebase (graph from knowledge_graph).")
    ap.add_argument("root")
    ap.add_argument("--level", choices=["file", "directory"], default="file")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    from knowledge_graph import build_graph  # only the CLI needs graphify
    kg = build_graph(a.root)
    g = collapse(filter_relations(kg.graph), by_file if a.level == "file" else by_directory)
    r = report(g)
    if a.json:
        print(json.dumps(r, indent=2, default=str))
        return 0
    print(f"{r['nodes']} {a.level}s, {r['edges']} dependencies, acyclic={r['is_acyclic']}, {r['build_layers']} build layers")
    print("\ncycles:", *(" -> ".join(map(str, c + c[:1])) for c in r["shortest_cycles"]) or ["none"], sep="\n  ")
    print("\nmost central:")
    for c in r["central"]:
        print(f"  {c['node']}  in={c['fan_in']} out={c['fan_out']} pagerank={c['pagerank']} betweenness={c['betweenness']}")
    print("\ncoupling:")
    for c in r["coupling"]:
        print(f"  {c['group']}  Ca={c['afferent']} Ce={c['efferent']} instability={c['instability']}")
    print("\nsingle points of failure:", [s["node"] for s in r["single_points_of_failure"]] or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
