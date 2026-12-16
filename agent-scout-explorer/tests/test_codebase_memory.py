import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("mcp")
from codebase_memory import CodebaseMemory, CodebaseMemoryError, _tables  # noqa: E402

needs_server = pytest.mark.skipif(not shutil.which("codebase-memory-mcp"), reason="codebase-memory-mcp not installed")

FILES = {
    "shop/models.py": "class Item:\n    def price(self):\n        return 1\n\n\nclass PriceError(Exception):\n    pass\n",
    "shop/cart.py": "from shop.models import Item\n\n\ndef total(items):\n    return sum(i.price() for i in items)\n\n\n"
                    "def checkout():\n    return total([Item()])\n",
    "shop/api.py": "from shop.cart import checkout\n\n\ndef handle_order():\n    # shortcut: no auth yet\n    return checkout()\n",
    "shop/util.py": "def fmt(x):\n    return str(x)\n",
    "admin/util.py": "def fmt(x):\n    return repr(x)\n\n\ndef report():\n    return fmt(1)\n",  # second fmt: ambiguous
}


def test_tables_normalization():
    flat = _tables({"cols": ["a", "b"], "rows": [[1, 2]], "total": 1})
    assert flat == {"total": 1, "rows": [{"a": 1, "b": 2}]}
    cypher = _tables({"columns": ["f.name"], "rows": [["x"]]})
    assert cypher == {"rows": [{"f.name": "x"}]}
    grouped = _tables({"qn_rule": "...", "cols": ["name", "hop"],
                       "groups": [{"qn_prefix": "p.mod", "file": "mod.py", "rows": [["f", 1], ["g", 2]]}]})
    assert grouped["rows"] == [{"name": "f", "hop": 1, "qn_prefix": "p.mod", "file": "mod.py", "qn": "p.mod.f"},
                               {"name": "g", "hop": 2, "qn_prefix": "p.mod", "file": "mod.py", "qn": "p.mod.g"}]
    assert _tables({"callers": {"cols": ["name"], "groups": []}, "n": [1]}) == {"callers": {"rows": []}, "n": [1]}


@pytest.fixture(scope="module")
def indexed(tmp_path_factory):
    root = tmp_path_factory.mktemp("cbm")
    for p, text in FILES.items():
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_text(text, encoding="utf-8")
    before = sorted(p.relative_to(root) for p in root.rglob("*"))
    with CodebaseMemory() as mem:
        result = mem.index(root)
    assert sorted(p.relative_to(root) for p in root.rglob("*")) == before  # repository not written to
    yield root, result
    with CodebaseMemory() as mem:  # leave the user's persistent store as it was
        mem.delete(result["project"])


@needs_server
def test_retrieval(indexed):
    root, result = indexed
    assert result["status"] == "indexed" and result["nodes"] > 0
    with CodebaseMemory() as mem:
        project = mem.project_for(root)
        assert project == result["project"]
        assert [r["name"] for r in mem.search(project, name_pattern=".*Error$", label="Class")] == ["PriceError"]
        hits = mem.search(project, "checkout")
        assert hits[0]["qn"].endswith("cart.checkout") and hits[0]["file"] == "shop/cart.py"
        callers = mem.trace(project, "total", direction="inbound", depth=2)["callers"]["rows"]
        assert {(r["name"], r["hop"]) for r in callers} == {("checkout", 1), ("handle_order", 2)}
        callees = mem.trace(project, "checkout", direction="outbound", depth=1)["callees"]["rows"]
        assert "total" in {r["name"] for r in callees}
        snip = mem.snippet(project, "total")
        assert snip["start_line"] == 4 and "def total(items):" in snip["source"]
        assert [r["name"] for r in mem.outline(project, "shop/models.py")["rows"]][:2] == ["Item", "price"]
        rows = mem.query(project, "MATCH (f:Function)-[:CALLS]->(g:Function {name: 'checkout'}) RETURN f.name")["rows"]
        assert rows == [{"f.name": "handle_order"}]
        assert mem.search_code(project, "shortcut:")["rows"][0]["file"] == "shop/api.py"
        assert mem.architecture(project)["total_nodes"] == result["nodes"]


@needs_server
def test_ambiguous_names(indexed):
    _, result = indexed
    project = result["project"]
    with CodebaseMemory() as mem:
        with pytest.raises(CodebaseMemoryError, match="Candidates") as e:
            mem.trace(project, "fmt", direction="inbound")
        files = {s["file_path"] for s in e.value.suggestions}
        assert files == {"shop/util.py", "admin/util.py"}
        qn = next(s["qualified_name"] for s in e.value.suggestions if s["file_path"] == "admin/util.py")
        callers = mem.trace(project, qn, direction="inbound", depth=1)["callers"]["rows"]
        assert [r["name"] for r in callers] == ["report"]


@needs_server
def test_persistence_across_sessions(indexed):
    _, result = indexed
    project = result["project"]
    with CodebaseMemory() as mem:
        mem.update_adr(project, "## DECISION\nCart totals are computed in shop.cart, never in the API layer.\n")
    with CodebaseMemory() as mem:  # a new server process reads the same store, without re-indexing
        assert "never in the API layer" in mem.adr(project)["content"]
        assert mem.search(project, "total")[0]["file"] == "shop/cart.py"


@needs_server
def test_errors(tmp_path):
    with CodebaseMemory() as mem:
        with pytest.raises(CodebaseMemoryError, match="not found"):
            mem.search("no-such-project-xyz", "x")
        with pytest.raises(CodebaseMemoryError, match="unknown tool"):
            mem.call("no_such_tool")
        with pytest.raises(CodebaseMemoryError):
            mem.index(tmp_path / "missing")
        assert mem.project_for(tmp_path) is None
    with pytest.raises(CodebaseMemoryError):
        CodebaseMemory("no-such-mcp-server-binary")
