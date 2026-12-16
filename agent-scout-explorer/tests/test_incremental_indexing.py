import os
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repository_discovery import find_fd  # noqa: E402
from incremental_indexing import IncrementalIndexer, _merge  # noqa: E402
from metadata_storage import ChangeSet, MetadataStore  # noqa: E402

try:
    find_fd()
except Exception:
    pytest.skip("fd not installed", allow_module_level=True)


class Recorder:
    """A fake indexer: remembers what it was asked to index and remove; fails on files containing BAD."""

    def __init__(self, root):
        self.root, self.indexed, self.removed, self.calls = root, [], [], 0

    def index(self, paths):
        self.calls += 1
        if any("BAD" in (self.root / p).read_text() for p in paths):
            raise ValueError("cannot parse")
        self.indexed += paths

    def remove(self, paths):
        self.removed += paths


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    for p in ["a.py", "b.py", "pkg/c.py", "notes.md"]:
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_text(f"# {p}\n", encoding="utf-8")
    return root


def test_detects_same_size_edit_in_the_same_clock_tick(repo):
    with MetadataStore(repo, ":memory:") as s:
        s.scan()
        f = repo / "a.py"
        st = f.stat()
        f.write_text("# A.PY\n", encoding="utf-8")  # same size
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))  # and same mtime, as on a coarse clock
        assert s.scan().modified == ["a.py"]


def test_update_runs_indexers_only_on_changes(repo):
    with MetadataStore(repo, ":memory:") as s:
        inc = IncrementalIndexer(s)
        py, every = Recorder(repo), Recorder(repo)
        inc.register("py", py.index, remove=py.remove, languages={"python"}, batch_size=2)
        inc.register("all", every.index, remove=every.remove)
        r = inc.update()
        assert sorted(py.indexed) == ["a.py", "b.py", "pkg/c.py"] and py.calls == 2  # batches of 2
        assert sorted(every.indexed) == ["a.py", "b.py", "notes.md", "pkg/c.py"]
        assert r.indexers["py"].indexed == 3 and not inc.update().changes  # nothing changed: nothing runs
        assert py.calls == 2

        py.indexed.clear()
        (repo / "a.py").write_text("x = 1  # edited\n", encoding="utf-8")
        (repo / "b.py").unlink()
        (repo / "pkg/c.py").rename(repo / "pkg/d.py")
        r = inc.update()
        assert (r.changes.modified, r.changes.removed, r.changes.renamed) == (["a.py"], ["b.py"], [("pkg/c.py", "pkg/d.py")])
        assert sorted(py.indexed) == ["a.py", "pkg/d.py"] and sorted(py.removed) == ["b.py", "pkg/c.py"]
        assert s.pending("py", language="python") == []


def test_failures_are_isolated_and_retried(repo):
    with MetadataStore(repo, ":memory:") as s:
        inc = IncrementalIndexer(s)
        rec = Recorder(repo)
        inc.register("py", rec.index, languages={"python"})
        (repo / "b.py").write_text("BAD\n", encoding="utf-8")
        r = inc.update()
        assert list(r.indexers["py"].failed) == ["b.py"] and "cannot parse" in r.indexers["py"].failed["b.py"]
        assert sorted(rec.indexed) == ["a.py", "pkg/c.py"]  # the bad file did not block the batch
        assert s.state("py")["py"]["failed"] == 1
        rec.indexed.clear()
        assert inc.update().indexers["py"].failed == {"b.py": "ValueError: cannot parse"} and rec.indexed == []
        (repo / "b.py").write_text("fixed = True\n", encoding="utf-8")
        assert inc.update().indexers["py"].indexed == 1 and rec.indexed == ["b.py"]


def test_removals_survive_a_crash_and_a_failing_remove(repo):
    db = repo.parent / "meta.sqlite"
    with MetadataStore(repo, db) as s:
        inc = IncrementalIndexer(s)
        rec = Recorder(repo)
        inc.register("py", rec.index, remove=rec.remove)
        inc.update()
        (repo / "a.py").unlink()
        s.scan()  # the scan saw the removal, then the process "crashed" before indexing
    with MetadataStore(repo, db) as s:
        inc = IncrementalIndexer(s)
        calls = []

        def flaky_remove(paths):
            calls.append(paths)
            if len(calls) == 1:
                raise OSError("index locked")
        inc.register("py", rec.index, remove=flaky_remove)
        with pytest.raises(OSError):
            inc.update()
        inc.update()  # not acknowledged the first time: delivered again
        assert calls == [["a.py"], ["a.py"]]
        inc.update()
        assert len(calls) == 2  # acknowledged: not delivered a third time
        (repo / "a.py").write_text("# back\n")  # re-created: indexed, not removed
        r = inc.update()
        assert r.indexers["py"].indexed == 1 and len(calls) == 2


def test_watch_settles_bursts_into_one_update(repo):
    with MetadataStore(repo, ":memory:", ) as s:
        inc = IncrementalIndexer(s)
        rec = Recorder(repo)
        inc.register("py", rec.index, languages={"python"})
        inc.update()
        rec.indexed.clear()
        reports = []

        def edit():
            time.sleep(0.3)
            for i in range(3):  # a burst of writes, as an editor or `git checkout` does
                (repo / "a.py").write_text(f"v = {i}  # {'x' * i}\n", encoding="utf-8")
                (repo / f"new{i}.py").write_text("n = 1\n", encoding="utf-8")
                time.sleep(0.2)
        t = threading.Thread(target=edit)
        t.start()
        inc.watch(interval=0.2, settle=1.0, on_update=reports.append, max_updates=1)
        t.join()
        assert len(reports) == 1 and sorted(rec.indexed) == ["a.py", "new0.py", "new1.py", "new2.py"]
        stop = threading.Event()
        stop.set()
        inc.watch(stop=stop)  # returns at once when stopped


def test_merge():
    a = ChangeSet(added=["n.py", "t.py"], modified=["m.py"], removed=["r.py"])
    b = ChangeSet(added=["r.py"], modified=["n.py"], removed=["t.py", "m.py"], unchanged=7)
    m = _merge(a, b)
    assert (m.added, m.modified, m.removed, m.unchanged) == (["n.py"], ["r.py"], ["m.py"], 7)
