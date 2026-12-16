import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repository_discovery import find_fd  # noqa: E402
from metadata_storage import MetadataError, MetadataStore, ingest_knowledge_graph  # noqa: E402

try:
    find_fd()
except Exception:
    pytest.skip("fd not installed", allow_module_level=True)


@pytest.fixture
def repo(tmp_path):
    files = {"app/models.py": "class Cart:\n    def total(self):\n        return 0\n",
             "app/views.py": "from app.models import Cart\n\ndef show():\n    return Cart().total()\n",
             ".github/ci.yml": "on: push\n", "node_modules/x/i.js": "1"}
    for p, text in files.items():
        (tmp_path / "repo" / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "repo" / p).write_text(text, encoding="utf-8")
    return tmp_path / "repo"


def touch_later(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))  # mtime clocks can be coarse


def test_scan_and_indexing_state(repo, tmp_path):
    db = tmp_path / "meta.sqlite"
    with MetadataStore(repo, db) as s:
        cs = s.scan(hidden=True)
        assert sorted(cs.added) == [".github/ci.yml", "app/models.py", "app/views.py"]  # node_modules excluded
        assert s.file("app/models.py")["language"] == "python" and s.file(".\\app\\views.py")
        assert [f["path"] for f in s.files(under="app")] == ["app/models.py", "app/views.py"]
        assert s.pending("idx") == [".github/ci.yml", "app/models.py", "app/views.py"]
        s.mark_indexed("idx", "app/models.py")
        s.mark_indexed("idx", "app/views.py", ok=False, error="boom")
        s.mark_indexed("idx", ".github/ci.yml")
        assert s.pending("idx") == ["app/views.py"] and s.pending("idx", retry_failed=False) == []
        assert s.state("idx")["idx"] | {"last_indexed": None} == {"current": 2, "stale": 0, "failed": 1, "never": 0,
                                                                    "last_indexed": None}
        touch_later(repo / "app/models.py", "class Cart:\n    pass\n")
        os.utime(repo / ".github/ci.yml")  # touched, content unchanged: not modified
        (repo / "app/views.py").unlink()
        (repo / "app/new.py").write_text("x = 1\n")
        cs = s.scan(hidden=True)
        assert (cs.added, cs.modified, cs.removed) == (["app/new.py"], ["app/models.py"], ["app/views.py"])
        assert s.pending("idx") == ["app/models.py", "app/new.py"]
        assert s.state()["idx"]["stale"] == 1
    with MetadataStore(repo, db) as s:  # persisted
        assert s.scan(hidden=True).unchanged == 3
        with pytest.raises(MetadataError):
            s.mark_indexed("idx", "nope.py")
    with pytest.raises(MetadataError):
        MetadataStore(tmp_path, db)  # the database belongs to another root


def test_symbols_relationships_and_resolution(repo):
    with MetadataStore(repo, ":memory:") as s:
        s.scan()
        s.replace_file("app/views.py", [{"key": "show", "name": "show", "kind": "function", "start_line": 3}],
                       [{"src": None, "kind": "imports", "dst": "Cart", "line": 1},
                        {"src": "show", "kind": "calls", "dst": "Cart.total", "dst_path": "app/models.py", "line": 4},
                        {"src": "show", "kind": "calls", "dst": "print", "line": 4}], source="t")
        assert s.relations("Cart.total", direction="in") == []  # target not stored yet
        models = [{"key": "C", "name": "Cart", "kind": "class", "start_line": 1},
                  {"key": "t", "name": "total", "kind": "method", "start_line": 2, "parent": "C"}]
        s.replace_file("app/models.py", models, source="t")
        assert s.resolve() == 2  # Cart (by name) and Cart.total (qualified, in that file); print stays external
        assert s.file_dependencies() == {"app/views.py": ["app/models.py"]}
        callers = s.relations("Cart.total", direction="in")
        assert [(c["src"], c["kind"], c["resolved"]) for c in callers] == [("show", "calls", 1)]
        assert {r["dst"] for r in s.relations("show")} == {"Cart.total", "print"}
        assert s.symbols("total")[0]["parent"] == "Cart" and s.symbols(qualified_name="Cart.*")[0]["name"] == "total"
        # re-indexing the target file unlinks, resolve() relinks; nothing is lost
        s.replace_file("app/models.py", models, source="t")
        assert s.stats()["unresolved"] == 3 and s.resolve() == 2
        # another source's symbols for the same file are untouched
        s.replace_file("app/models.py", [{"key": 1, "name": "Cart"}], source="other")
        assert len(s.symbols("Cart")) == 2
        with pytest.raises(MetadataError):
            s.replace_file("app/models.py", [{"key": 2, "name": "m", "parent": "missing"}], source="t")
        assert len(s.symbols(source="t", path="app/models.py")) == 2  # failed replace rolled back
        # deleting the file (scan) cascades
        (repo / "app/models.py").unlink()
        s.scan()
        assert s.symbols("Cart") == [] and s.relations("show")[0]["resolved"] == 0


def test_ingest_knowledge_graph(repo):
    pytest.importorskip("graphify")
    from knowledge_graph import build_graph
    with MetadataStore(repo, ":memory:") as s:
        s.scan()
        counts = ingest_knowledge_graph(s, build_graph(repo))
        assert counts["files"] == 2 and s.pending("graphify", language="python") == []
        total = s.symbols("total")
        assert total and total[0]["kind"] == "method" and total[0]["parent"] == "Cart"
        assert s.symbols("Cart")[0]["kind"] == "class" and s.symbols("show")[0]["kind"] == "function"
        # graphify records Cart().total() as a call to Cart (it does not resolve the method)
        calls = s.relations("Cart", direction="in", kind="calls")
        assert [(c["src"], c["path"], c["dst_file"], c["resolved"]) for c in calls] == [
            ("show", "app/views.py", "app/models.py", 1)]


def test_delete(repo, tmp_path):
    db = tmp_path / "meta.sqlite"
    s = MetadataStore(repo, db)
    s.scan()
    s.mark_indexed("idx", "app/models.py")
    deleted = s.delete()
    assert str(db) in deleted and not any(tmp_path.glob("meta.sqlite*"))
    assert (repo / "app/models.py").exists()  # the repository is untouched
    with MetadataStore(repo, db) as fresh:  # starts empty
        assert fresh.stats()["files"] == 0
    assert MetadataStore(repo, ":memory:").delete() == []
