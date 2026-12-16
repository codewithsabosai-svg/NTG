"""Code knowledge graph with graphify (https://github.com/safishamsi/graphify, PyPI: graphifyy).

graphify extracts code entities (files, classes, functions, methods, docstrings) and their relationships
(calls, imports, inherits, references, contains, ...) with tree-sitter into a NetworkX graph, then groups
them into communities (Leiden) that approximate the architecture's modules. No LLM is used.

Every edge carries graphify's confidence: EXTRACTED (read from the source) or INFERRED (heuristic, e.g.
cross-file `uses` guessed from imports). Inferred edges can be wrong; they are reported, not hidden.

Files come from repository_discovery (fd, .gitignore-aware). Extraction runs in a worker process whose
working directory is the cache folder, because graphify writes its cache to the current directory: the
analyzed repository is never written to.
Usage: python knowledge_graph.py ROOT [--json] [--out graph.json] [--cache-dir DIR]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import networkx as nx
from graphify.affected import affected_nodes, resolve_seed
from graphify.analyze import find_import_cycles, god_nodes, surprising_connections
from graphify.build import build_from_json
from graphify.cluster import cluster, score_all
from graphify.export import to_json

from repository_discovery import VENDORED_DIRS, discover

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_IMPORT_RELATIONS = ("imports", "imports_from")
_WORKER = '''import json, os, sys
from pathlib import Path
from graphify.extract import extract
if __name__ == "__main__":  # guard: extract() may start a process pool (spawn re-imports this file)
    paths = [Path(p) for p in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))]
    result = extract(paths)
    # graphify makes source_file relative to the files' common folder (src/ when all code is under src/),
    # not to the repository: rebase onto the repository root.
    common = (paths[0].parent if len(paths) == 1 else Path(os.path.commonpath(paths))) if paths else None
    repo = Path(sys.argv[3])
    if common is not None and common.resolve() != repo.resolve():
        for bucket in ("nodes", "edges", "hyperedges"):
            for item in result.get(bucket, []):
                src = item.get("source_file")
                if src and not Path(src).is_absolute():
                    item["source_file"] = (common / src).resolve().relative_to(repo.resolve()).as_posix()
    Path(sys.argv[2]).write_text(json.dumps(result), encoding="utf-8")
'''


class GraphError(RuntimeError):
    """Extraction failed or a query names no node."""


@dataclass
class KnowledgeGraph:
    graph: nx.DiGraph
    communities: dict[int, list[str]]
    root: Path

    # ---------- overview ----------
    def summary(self) -> dict:
        g = self.graph
        return {
            "nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
            "files": len({d.get("source_file") for _, d in g.nodes(data=True) if d.get("source_file")}),
            "communities": len(self.communities),
            "relations": dict(Counter(d.get("relation") for *_, d in g.edges(data=True)).most_common()),
            "confidence": dict(Counter(d.get("confidence") for *_, d in g.edges(data=True))),
        }

    def architecture(self, top_members: int = 8) -> list[dict]:
        """Communities as architectural modules: their files, most-connected members, cohesion, and how
        many edges link them to each other community (coupling)."""
        g, member_of = self.graph, self._community_of()
        cohesion = score_all(g.to_undirected(as_view=True), self.communities)
        out = []
        for cid, nodes in sorted(self.communities.items(), key=lambda kv: -len(kv[1])):
            files = Counter(g.nodes[n].get("source_file") for n in nodes if g.nodes[n].get("source_file"))
            members = sorted(nodes, key=lambda n: -g.degree(n))[:top_members]
            links = Counter(member_of[v] for n in nodes for v in nx.all_neighbors(g, n)
                            if member_of.get(v, cid) != cid)
            out.append({"community": cid, "size": len(nodes), "cohesion": round(cohesion.get(cid, 0.0), 3),
                        "files": [f for f, _ in files.most_common()],
                        "key_members": [self._label(n) for n in members],
                        "linked_communities": dict(links.most_common())})
        return out

    def module_dependencies(self) -> dict[str, list[str]]:
        """File -> files it imports from, inside the repository (from import edges)."""
        deps: dict[str, set[str]] = {}
        for u, v, d in self.graph.edges(data=True):
            if d.get("relation") in _IMPORT_RELATIONS:
                a, b = self.graph.nodes[u].get("source_file"), self.graph.nodes[v].get("source_file")
                if a and b and a != b:
                    deps.setdefault(a, set()).add(b)
        return {f: sorted(ds) for f, ds in sorted(deps.items())}

    def hubs(self, top_n: int = 10) -> list[dict]:
        """Most-connected entities: the core abstractions."""
        return god_nodes(self.graph, top_n)

    def surprising(self, top_n: int = 5) -> list[dict]:
        """Cross-module links not obvious from file structure (often INFERRED: check `confidence`)."""
        return surprising_connections(self.graph, self.communities, top_n)

    def import_cycles(self) -> list[dict]:
        return find_import_cycles(self.graph)

    # ---------- entity queries ----------
    def find(self, query: str, limit: int = 20) -> list[dict]:
        """Nodes whose label or id contains query (case-insensitive), most-connected first."""
        q = query.lower()
        hits = [n for n, d in self.graph.nodes(data=True) if q in n.lower() or q in d.get("label", "").lower()]
        return [self._node(n) for n in sorted(hits, key=lambda n: -self.graph.degree(n))[:limit]]

    def neighbors(self, query: str) -> dict:
        """A node with its outgoing and incoming relationships."""
        n = self._resolve(query)
        g = self.graph
        return {"node": self._node(n),
                "outgoing": [self._edge(v, d) for _, v, d in g.out_edges(n, data=True)],
                "incoming": [self._edge(u, d) for u, _, d in g.in_edges(n, data=True)]}

    def path(self, source: str, target: str) -> list[dict]:
        """Shortest chain of relationships linking two entities, in either edge direction."""
        a, b = self._resolve(source), self._resolve(target)
        try:
            nodes = nx.shortest_path(self.graph.to_undirected(as_view=True), a, b)
        except nx.NetworkXNoPath:
            return []
        steps = []
        for u, v in zip(nodes, nodes[1:]):
            forward = self.graph.has_edge(u, v)
            d = self.graph.edges[u, v] if forward else self.graph.edges[v, u]
            steps.append({"from": self._label(u), "relation": d.get("relation"), "to": self._label(v),
                          "direction": "forward" if forward else "reverse", "confidence": d.get("confidence")})
        return steps

    def impact(self, query: str, depth: int = 2) -> list[dict]:
        """What depends on an entity (reverse calls/imports/inherits/references...), up to depth hops."""
        n = self._resolve(query)
        return [{"id": h.node_id, "label": self._label(h.node_id), "depth": h.depth, "via": h.via_relation,
                 "file": self.graph.nodes[h.node_id].get("source_file") or None}
                for h in affected_nodes(self.graph, n, depth=depth)]

    def save(self, path: str | Path) -> None:
        """graphify's graph.json: readable by the graphify CLI (query, path, explain, affected)."""
        to_json(self.graph, self.communities, str(path), force=True)

    # ---------- helpers ----------
    def _resolve(self, query: str) -> str:
        """Node id for an id or a name. graphify's resolver refuses names shared by several nodes."""
        n = query if query in self.graph else resolve_seed(self.graph, query)
        if n is None:
            bare = query.strip(".").removesuffix("()")
            same = [m for m, d in self.graph.nodes(data=True) if d.get("label", "").strip(".").removesuffix("()") == bare]
            hint = f"; {len(same)} nodes share that name, pass one id: {same[:10]}" if len(same) > 1 else "; try find()"
            raise GraphError(f"no unique node matches {query!r}{hint}")
        return n

    def _community_of(self) -> dict[str, int]:
        return {n: cid for cid, nodes in self.communities.items() for n in nodes}

    def _label(self, n: str) -> str:
        return self.graph.nodes[n].get("label", n)

    def _node(self, n: str) -> dict:
        d = self.graph.nodes[n]
        return {"id": n, "label": d.get("label", n), "kind": d.get("file_type"), "file": d.get("source_file") or None,
                "location": d.get("source_location") or None, "degree": self.graph.degree(n)}

    def _edge(self, other: str, d: dict) -> dict:
        return {"relation": d.get("relation"), "node": self._label(other), "id": other,
                "confidence": d.get("confidence"), "file": d.get("source_file") or None,
                "location": d.get("source_location") or None}


def build_graph(root: str | Path, *, cache_dir: str | Path | None = None, timeout: float = 1800.0,
                resolution: float = 1.0, max_file_bytes: int | None = 1_000_000,
                exclude: Iterable[str] = VENDORED_DIRS) -> KnowledgeGraph:
    """Extract, build and cluster the knowledge graph of root. cache_dir keeps graphify's per-file cache
    between runs (faster rebuilds); by default a temporary folder is used and discarded. graphify never
    caches JS/TS-family files (.js .ts .tsx .mjs .vue .svelte ...), so the cache only speeds up other languages.

    max_file_bytes skips larger files: they are almost always bundles or minified code, whose one-letter
    functions otherwise dominate the hubs and the largest community. None keeps everything.

    Files are those repository_discovery lists: .gitignore is honored (inside a git repository or not), and
    `exclude` folders (default VENDORED_DIRS: node_modules, dist, .venv, ...) are skipped even when no
    .gitignore lists them. Pass exclude=() to graph them too."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise GraphError(f"not a directory: {root}")
    files = [str(root / p) for p in discover(root, kind="file", exclude=exclude)
             if max_file_bytes is None or (root / p).stat().st_size <= max_file_bytes]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(cache_dir).resolve() if cache_dir else Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        (Path(tmp) / "paths.json").write_text(json.dumps(files), encoding="utf-8")
        (Path(tmp) / "worker.py").write_text(_WORKER, encoding="utf-8")
        out = Path(tmp) / "extraction.json"
        try:
            proc = subprocess.run([sys.executable, str(Path(tmp) / "worker.py"), str(Path(tmp) / "paths.json"), str(out),
                                   str(root)],
                                  cwd=work, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL,
                                  creationflags=_NO_WINDOW)
        except subprocess.TimeoutExpired as e:
            raise GraphError(f"graphify extraction timed out after {timeout}s") from e
        if proc.returncode != 0 or not out.is_file():
            raise GraphError(f"graphify extraction failed: {proc.stderr.decode('utf-8', 'replace').strip()[-2000:]}")
        extraction = json.loads(out.read_text(encoding="utf-8"))
    g = build_from_json(extraction, directed=True, root=root)
    communities = cluster(g, resolution=resolution) if g.number_of_nodes() else {}
    return KnowledgeGraph(g, communities, root)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build a code knowledge graph and print its architecture.")
    ap.add_argument("root")
    ap.add_argument("--json", action="store_true", help="print the overview as JSON")
    ap.add_argument("--out", help="also save graphify graph.json here")
    ap.add_argument("--cache-dir", help="keep graphify's extraction cache here between runs")
    a = ap.parse_args(argv)
    kg = build_graph(a.root, cache_dir=a.cache_dir)
    if a.out:
        kg.save(a.out)
    overview = {"summary": kg.summary(), "architecture": kg.architecture(), "module_dependencies": kg.module_dependencies(),
                "hubs": kg.hubs(), "import_cycles": kg.import_cycles(), "surprising": kg.surprising()}
    if a.json:
        print(json.dumps(overview, indent=2, default=str))
        return 0
    s = overview["summary"]
    print(f"{s['nodes']} nodes, {s['edges']} edges, {s['files']} files, {s['communities']} communities; confidence {s['confidence']}")
    for c in overview["architecture"]:
        print(f"\ncommunity {c['community']}  size {c['size']}  cohesion {c['cohesion']}  links {c['linked_communities']}")
        print(f"  files: {', '.join(c['files'][:6])}{' ...' if len(c['files']) > 6 else ''}")
        print(f"  key:   {', '.join(c['key_members'])}")
    print("\nmodule dependencies:")
    for f, deps in overview["module_dependencies"].items():
        print(f"  {f} -> {', '.join(deps)}")
    print("\nhubs:", ", ".join(f"{h['label']} ({h['degree']})" for h in overview["hubs"]))
    print("import cycles:", overview["import_cycles"] or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
