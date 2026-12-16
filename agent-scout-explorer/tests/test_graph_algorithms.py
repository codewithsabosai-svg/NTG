import sys
from pathlib import Path

import networkx as nx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_algorithms import (build_order, by_directory, by_file, centrality, collapse, coupling,  # noqa: E402
                              cycles, dependencies, dependency_path, dependents, filter_relations, from_mapping,
                              impact, redundant_dependencies, report, single_points_of_failure, unused)

# api -> service -> repo -> db ; api -> db (redundant) ; service -> cache ; cli -> api ; a <-> b cycle
DEPS = {"cli": ["api"], "api": ["service", "db"], "service": ["repo", "cache"], "repo": ["db"],
        "a": ["b"], "b": ["a", "db"]}


@pytest.fixture
def g():
    return from_mapping(DEPS)


def test_traversal(g):
    assert dependencies(g, "api") == {"service": 1, "db": 1, "repo": 2, "cache": 2}
    assert dependencies(g, "api", depth=1) == {"service": 1, "db": 1}
    assert dependents(g, "db") == {"api": 1, "repo": 1, "b": 1, "service": 2, "a": 2, "cli": 2}
    assert impact(g, ["repo", "cache"]) == {"service": 1, "api": 2, "cli": 3}
    assert dependency_path(g, "cli", "db") == ["cli", "api", "db"]
    assert dependency_path(g, "db", "cli") == []
    with pytest.raises(KeyError):
        dependencies(g, "nope")


def test_build_order_and_cycles(g):
    layers = build_order(g)
    assert layers[0] == ["cache", "db"] and layers[-1] == ["cli"]
    assert any({"a", "b"} <= set(layer) for layer in layers)  # a cycle's members share one layer
    position = {n: i for i, layer in enumerate(layers) for n in layer}
    assert all(position[u] > position[v] for u, v in g.edges() if {u, v} != {"a", "b"})
    c = cycles(g)
    assert c["components"] == [["a", "b"]] and c["cycles"] == [["a", "b"]] and not c["cycles_truncated"]
    g.add_edge("db", "db")
    assert ["db"] in cycles(g)["components"]  # self-loop is a cycle


def test_relationship_analysis(g):
    top = centrality(g, top_n=3)
    assert top[0]["node"] == "db" and top[0]["fan_in"] == 3
    by_node = {r["group"]: r for r in coupling(g)}
    assert by_node["db"]["instability"] == 0.0 and by_node["cli"]["instability"] == 1.0
    assert by_node["service"]["afferent"] == 1 and by_node["service"]["efferent"] == 2
    layer = {"cli": "ui", "api": "ui", "service": "core", "repo": "core", "cache": "core", "db": "data", "a": "x", "b": "x"}
    groups = {r["group"]: r for r in coupling(g, layer.get)}
    assert (groups["ui"]["efferent"], groups["data"]["afferent"]) == (2, 3)
    assert redundant_dependencies(g) == [("api", "db")]  # also reachable via service -> repo -> db
    # api cuts off cli, service cuts off cache, db cuts off the a/b pair, b cuts off a; repo is on a loop
    spof = {r["node"]: r["pieces_after_removal"] for r in single_points_of_failure(g)}
    assert spof == {"api": 2, "service": 2, "db": 2, "b": 2}
    assert unused(g) == ["cli"] and unused(g, entry_points=["cli"]) == []


def test_graphify_style_graph():
    g = nx.DiGraph()
    nodes = {"m.py": "pkg/m.py", "m.f": "pkg/m.py", "n.py": "pkg/n.py", "n.g": "pkg/n.py", "t.py": "tests/t.py",
             "os": "", "README.md": "README.md", "ref_vitest": "pkg/package.json"}
    types = {"README.md": "document", "ref_vitest": "concept"}
    for n, f in nodes.items():
        g.add_node(n, source_file=f, file_type=types.get(n, "code"))
    g.add_edge("m.py", "m.f", relation="contains")
    g.add_edge("m.f", "n.g", relation="calls")
    g.add_edge("m.f", "n.g", relation="calls")
    g.add_edge("m.py", "os", relation="imports")
    g.add_edge("t.py", "m.f", relation="calls")
    g.add_edge("README.md", "m.py", relation="references")  # doc link: not a code dependency
    g.add_edge("t.py", "ref_vitest", relation="imports_from")  # external package, anchored to a manifest
    deps = filter_relations(g)
    assert not deps.has_edge("m.py", "m.f")  # structural relation dropped
    files = collapse(deps, by_file)
    assert set(files) == {"pkg/m.py", "pkg/n.py", "tests/t.py"}  # "os", the doc and the package dropped
    assert files.edges["pkg/m.py", "pkg/n.py"]["weight"] == 1 and files.has_edge("tests/t.py", "pkg/m.py")
    dirs = collapse(deps, by_directory)
    assert list(dirs.edges()) == [("tests", "pkg")]  # pkg/m -> pkg/n is internal to pkg


def test_report_and_scale():
    big = nx.gnp_random_graph(3000, 0.002, seed=1, directed=True)
    r = report(big)
    assert r["nodes"] == 3000 and len(r["central"]) == 10  # betweenness sampled: finishes quickly
    assert len(cycles(big, max_length=4, limit=5)["cycles"]) <= 5
    assert report(nx.DiGraph())["nodes"] == 0
