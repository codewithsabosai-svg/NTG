import json
import os
import shutil
import socket
import subprocess
import sys

import pytest

from scout import run_phase1
from scout.retrieval import (Budget, ExcerptRequest, FileFilter, RetrievalLimits, RetrievalService, RipgrepEngine,
                             SearchRequest)
from scout.retrieval.ripgrep import _kill

from conftest import snapshot, write_tree

RG = shutil.which("rg")
requires_rg = pytest.mark.skipif(RG is None, reason="ripgrep (rg) not installed: integration test skipped")


def make(tmp_path, files, **limits):
    write_tree(tmp_path, files)
    state = run_phase1(str(tmp_path), "phase2 test")
    return RetrievalService.from_state(state, limits=RetrievalLimits(**limits))


def S(*patterns, **kw):
    return SearchRequest(list(patterns), **kw)


def locs(res):
    return [(m.path, m.line) for m in res.matches]


# ====================== real ripgrep integration ======================

@requires_rg
def test_literal_vs_regex(tmp_path):
    svc = make(tmp_path, {"a.py": "a.b\naxb\n"})
    assert locs(svc.search(S("a.b"))) == [("a.py", 1)]
    assert locs(svc.search(S("a.b", mode="regex"))) == [("a.py", 1), ("a.py", 2)]
    assert svc.search(S("a.b")).status == "ok"


@requires_rg
def test_case_modes(tmp_path):
    svc = make(tmp_path, {"a.py": "Token\ntoken\n"})
    assert len(svc.search(S("token")).matches) == 1
    assert len(svc.search(S("token", case="insensitive")).matches) == 2
    assert len(svc.search(S("token", case="smart")).matches) == 2
    assert len(svc.search(S("Token", case="smart")).matches) == 1


@requires_rg
def test_multiple_patterns_merge_provenance(tmp_path):
    svc = make(tmp_path, {"a.py": "alpha beta\nalpha\nbeta\n"})
    res = svc.search(S("alpha", "beta"))
    by = {m.line: m for m in res.matches}
    assert sorted(by) == [1, 2, 3]
    assert by[1].patterns == ["alpha", "beta"] and len(by[1].submatches) == 2
    assert by[2].patterns == ["alpha"] and by[3].patterns == ["beta"]
    assert res.coverage.searched_files == 1 and res.coverage.batches == {"completed": 2}


@requires_rg
def test_filters(tmp_path):
    svc = make(tmp_path, {
        "src/a.py": "X", "src/b.ts": "X", "docs/r.md": "X", "conf.yaml": "X", "big.py": "X" + "y" * 5000,
        "pyproject.toml": '[project]\nname="root"\n', "tools/sub/package.json": '{"name":"sub"}',
        "tools/sub/x.js": "X", "tools/y.js": "X",
    })
    paths = lambda flt: [f.path for f in svc.filter_files(flt).files]
    assert paths(FileFilter(languages=["python"])) == ["big.py", "src/a.py"]
    assert paths(FileFilter(extensions=["ts", ".md"])) == ["docs/r.md", "src/b.ts"]
    assert paths(FileFilter(directories=["src"])) == ["src/a.py", "src/b.ts"]
    assert paths(FileFilter(categories=["documentation"])) == ["docs/r.md"]
    assert paths(FileFilter(include=["*.js"], exclude=["tools/sub/"])) == ["tools/y.js"]
    assert paths(FileFilter(paths=["src\\a.py", "./conf.yaml"])) == ["conf.yaml", "src/a.py"]
    assert paths(FileFilter(languages=["python"], max_size=100)) == ["src/a.py"]
    assert paths(FileFilter(languages=["py"])) == paths(FileFilter(languages=["Python3"])) == ["big.py", "src/a.py"]
    assert paths(FileFilter(languages=["ts"])) == ["src/b.ts"]  # aliases resolve to the detected language
    assert paths(FileFilter(project_root=".", extensions=[".js"])) == ["tools/y.js"]  # nested project excluded
    assert paths(FileFilter(project_root="tools/sub")) == ["tools/sub/package.json", "tools/sub/x.js"]
    res = svc.search(S("X", filters=FileFilter(languages=["TypeScript"])))
    assert locs(res) == [("src/b.ts", 1)] and res.coverage.eligible_files == 1


@requires_rg
def test_invalid_scope_never_widens(tmp_path):
    svc = make(tmp_path, {"a.py": "X"})
    res = svc.search(S("X", filters=FileFilter(directories=["../outside"])))
    assert res.status == "failed" and res.errors[0]["code"] == "invalid_scope" and res.matches == []


@requires_rg
def test_safety_exclusions(tmp_path, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "leak.py").write_text("NEEDLE")
    svc_files = {"ok.py": "NEEDLE", ".env": "NEEDLE", "id_rsa": "NEEDLE", "img.png": b"NEEDLE",
                 "blob": b"\0\0NEEDLE", "node_modules/m/i.js": "NEEDLE", "late.txt": b"text\n\0NEEDLE\n"}
    write_tree(tmp_path, svc_files)
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(outside), str(tmp_path / "jn"))
    else:
        os.symlink(outside, tmp_path / "jn")
    svc = RetrievalService.from_state(run_phase1(str(tmp_path), "x"))
    res = svc.search(S("NEEDLE"))
    assert locs(res) == [("ok.py", 1)]
    assert res.coverage.skipped_files == {"binary_content": 1}  # late.txt: NUL found by ripgrep
    assert svc.filter_files().excluded == {"binary_content": 1}  # blob: sniffed binary in Phase 1


@requires_rg
def test_special_paths_and_argument_injection(tmp_path):
    svc = make(tmp_path, {"dir with space/ünï文.py": "hit --pre=calc\n", "a&b;$(x).py": "hit\n",
                          "-rf.py": "hit\n", "--files": "hit\n"})
    res = svc.search(S("hit"))
    assert sorted(p for p, _ in locs(res)) == sorted(["--files", "-rf.py", "a&b;$(x).py", "dir with space/ünï文.py"])
    inj = svc.search(S("--pre=calc"))  # a flag-like pattern is searched as text
    assert locs(inj) == [("dir with space/ünï文.py", 1)] and inj.status == "ok"
    sub = svc.search(S("hit", filters=FileFilter(paths=["dir with space\\ünï文.py"])))
    assert locs(sub) == [("dir with space/ünï文.py", 1)]
    assert sub.matches[0].submatches[0].char_start == 0


@requires_rg
def test_invalid_regex_and_partial(tmp_path):
    svc = make(tmp_path, {"a.py": "ok\n"})
    bad = svc.search(S("a(", mode="regex"))
    assert bad.status == "failed" and bad.errors[0]["code"] == "invalid_pattern"
    mixed = svc.search(S("a(", "ok", mode="regex"))
    assert mixed.status == "incomplete" and locs(mixed) == [("a.py", 1)]
    assert mixed.coverage.searched_files == 0 and mixed.coverage.partially_searched_files == 1


def test_request_validation(tmp_path):
    svc = make(tmp_path, {"a.py": "x"})
    for req in (S(), S(""), S("a\nb"), S("x" * 2000), S("a", "a"), S("a", mode="glob")):
        r = svc.search(req)
        assert r.status == "failed" and r.errors[0]["code"] == "invalid_request"


@requires_rg
def test_empty_scope_and_no_match(tmp_path):
    svc = make(tmp_path, {"a.py": "x"})
    assert svc.search(S("x", filters=FileFilter(languages=["Rust"]))).status == "empty_scope"
    r = svc.search(S("zzz"))
    assert r.status == "no_match" and r.coverage.searched_files == 1


def test_missing_ripgrep(tmp_path):
    write_tree(tmp_path, {"a.py": "x"})
    svc = RetrievalService.from_state(run_phase1(str(tmp_path), "x"), rg_executable=str(tmp_path / "no-rg.exe"))
    r = svc.search(S("x"))
    assert r.status == "failed" and r.errors[0]["code"] == "rg_unavailable" and r.engine["available"] is False


@requires_rg
def test_global_and_per_file_limits(tmp_path):
    files = {f"f{i}.py": "hit\n" * 50 for i in range(3)}
    svc = make(tmp_path, files, max_matches_per_file=5)
    r = svc.search(S("hit"))
    assert len(r.matches) == 15 and r.status == "ok"  # per-file limit is not a truncation of the search
    r = svc.search(S("hit", max_returned_matches=7))
    assert len(r.matches) == 7 and r.status == "incomplete" and "max_returned_matches" in r.coverage.truncation_reasons
    assert locs(r)[:5] == [("f0.py", i) for i in range(1, 6)]  # deterministic: path order


@requires_rg
def test_dedup_does_not_bypass_processed_budget(tmp_path):
    svc = make(tmp_path, {"a.py": "foo\n" * 10}, max_processed_matches=15)
    r = svc.search(S("foo", "fo"))  # both patterns hit the same 10 lines
    assert len(r.matches) == 10  # unique lines
    assert r.budget["processed_matches"] == 15 and "max_processed_matches" in r.coverage.truncation_reasons
    assert r.status == "incomplete"


@requires_rg
def test_shared_budget_across_requests(tmp_path):
    svc = make(tmp_path, {"a.py": "x\n" * 5, "b.py": "y\n" * 5}, max_returned_matches=6)
    b = svc.new_budget()
    r1, r2 = svc.search(S("x"), b), svc.search(S("y"), b)
    assert len(r1.matches) == 5 and len(r2.matches) == 1 and r2.status == "incomplete"
    r3 = svc.search(S("x"), b)
    assert r3.matches == [] and r3.coverage.batches == {"not_run": 1}


@requires_rg
def test_batching_matches_single_batch(tmp_path):
    files = {f"pkg/dir_{i:03d}/file_{i:03d}.py": f"needle {i}\n" for i in range(120)}
    write_tree(tmp_path, files)
    state = run_phase1(str(tmp_path), "x")
    one = RetrievalService.from_state(state).search(S("needle"))
    many = RetrievalService.from_state(state, limits=RetrievalLimits(max_cmdline_chars=600)).search(S("needle"))
    assert len(many.batches) >= 5 and many.coverage.batches == {"completed": len(many.batches)}
    assert locs(one) == locs(many) and len(one.matches) == 120 and many.coverage.searched_files == 120


@requires_rg
def test_oversized_event_and_output_cap(tmp_path):
    svc = make(tmp_path, {"min.js": "a" * 300_000 + "NEEDLE\nNEEDLE short\n"}, max_event_bytes=10_000)
    r = svc.search(S("NEEDLE"))
    assert locs(r) == [("min.js", 2)] and any("max_event_bytes" in w for w in r.warnings)
    svc2 = make(tmp_path, {"many.py": "NEEDLE\n" * 5000}, max_output_bytes=20_000, max_matches_per_file=10_000,
                max_returned_matches=10_000)
    r2 = svc2.search(S("NEEDLE", filters=FileFilter(paths=["many.py"])))
    assert r2.status == "incomplete" and "max_output_bytes" in r2.coverage.truncation_reasons
    assert r2.budget["output_bytes"] >= 20_000 and r2.coverage.searched_files == 0


# ====================== mocked subprocess (real child processes) ======================

class FakeRg(RipgrepEngine):
    """Real ripgrep for capability detection; the search process is replaced by a scripted child."""

    def __init__(self, *a, script: str, **k):
        super().__init__(*a, **k)
        self.script, self.procs = script, []

    def capabilities(self):
        return {"available": True, "executable": "rg", "version": "0.0.0", "json": True, "pcre2": False}

    def _spawn(self, args, stderr_file):
        p = subprocess.Popen([sys.executable, "-c", self.script], stdout=subprocess.PIPE, stderr=stderr_file,
                             stdin=subprocess.DEVNULL)
        self.procs.append(p)
        return p


def _svc_with(tmp_path, script, **limits):
    write_tree(tmp_path, {"a.py": "x\n"})
    st = run_phase1(str(tmp_path), "x")
    lim = RetrievalLimits(**limits)
    eng = FakeRg(tmp_path, lim, script=script)
    return RetrievalService.from_state(st, limits=lim, engine=eng), eng


def test_timeout_kills_and_reaps(tmp_path):
    svc, eng = _svc_with(tmp_path, "import time; time.sleep(30)", timeout_seconds=0.5)
    r = svc.search(S("x"))
    assert r.status == "incomplete" and "timeout" in r.coverage.truncation_reasons
    assert r.batches[0].status == "killed" and r.elapsed_seconds < 10
    assert all(p.poll() is not None for p in eng.procs)  # no orphan processes


def test_cumulative_output_cap_on_flood(tmp_path):
    flood = ("import sys\nline=b'{\"type\":\"summary\",\"data\":{}}\\n'\n"
             "while True: sys.stdout.buffer.write(line*1000)")
    svc, eng = _svc_with(tmp_path, flood, max_output_bytes=200_000)
    r = svc.search(S("x"))
    assert "max_output_bytes" in r.coverage.truncation_reasons and r.budget["output_bytes"] < 400_000
    assert all(p.poll() is not None for p in eng.procs)


def test_stderr_is_bounded(tmp_path):
    svc, _ = _svc_with(tmp_path, "import sys; sys.stderr.write('E'*500000); sys.exit(2)", max_stderr_bytes=100)
    r = svc.search(S("x"))
    assert len(r.batches[0].stderr) == 100 and r.batches[0].status == "partial_error"


def test_malformed_and_foreign_events_ignored(tmp_path):
    script = ("print('not json'); import json;"
              "print(json.dumps({'type':'match','data':{'path':{'text':'../evil.py'},'lines':{'text':'x'},"
              "'line_number':1,'absolute_offset':0,'submatches':[]}}))")
    svc, _ = _svc_with(tmp_path, script)
    r = svc.search(S("x"))
    assert r.matches == [] and any("outside the batch" in w for w in r.warnings)


def test_cancellation_reaps_process(tmp_path):
    write_tree(tmp_path, {"a.py": "x\n"})
    lim = RetrievalLimits()
    eng = FakeRg(tmp_path, lim, script="import time; print('{}', flush=True); time.sleep(30)")

    def cancel(ev):
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        eng._execute(["rg"], Budget(lim), cancel)
    assert eng.procs[0].poll() is not None


# ====================== excerpts ======================

@requires_rg
def test_excerpt_line_range_and_match_centered(tmp_path):
    body = "".join(f"line {i}\n" for i in range(1, 41))
    svc = make(tmp_path, {"a.py": body.replace("line 20\n", "line 20 TARGET\n")})
    r = svc.search(S("TARGET"))
    m = r.matches[0]
    assert (m.line, m.byte_offset) == (20, body.index("line 20"))
    ex = svc.read_excerpts([ExcerptRequest("a.py", match_id=m.match_id, context_lines=2),
                            ExcerptRequest("a.py", start_line=1, end_line=3)])
    a, b = ex.excerpts
    assert (a.start_line, a.end_line, a.text) == (1, 3, "line 1\nline 2\nline 3") and a.verification == "unverified"
    assert (b.start_line, b.end_line) == (18, 22) and b.text.splitlines()[2] == "line 20 TARGET"
    assert b.verification == "verified" and b.evidence.excerpt_lines == (18, 22) and b.evidence.line == 20
    assert b.verification_detail[0]["checks"]["line_number"] == "matches_derived_from_offset"


@requires_rg
def test_overlap_and_adjacent_merge(tmp_path):
    svc = make(tmp_path, {"a.py": "".join(f"{'HIT' if i in (10, 12, 30) else 'x'} {i}\n" for i in range(1, 60))},
               max_lines_per_excerpt=12)
    r = svc.search(S("HIT"))
    ex = svc.read_excerpts([ExcerptRequest("a.py", match_id=m.match_id, context_lines=3) for m in r.matches]
                           + [ExcerptRequest("a.py", start_line=16, end_line=20)])
    spans = [(x.start_line, x.end_line, len(x.match_ids)) for x in ex.excerpts]
    assert spans == [(7, 15, 2), (16, 20, 0), (27, 33, 1)]  # 7-13 + 9-15 merged; 16-20 adjacent but would exceed 12 lines
    lines = [l for x in ex.excerpts for l in range(x.start_line, x.end_line + 1)]
    assert len(lines) == len(set(lines))  # no line returned twice


@requires_rg
def test_long_lines_and_large_file_seek(tmp_path):
    big = "".join(f"row {i}\n" for i in range(200_000)) + "THE_END\n"
    svc = make(tmp_path, {"long.js": "x" * 50_000 + " HIT\nnext\n", "big.txt": big},
               max_search_file_bytes=10_000_000, max_scan_bytes=1_000)
    r = svc.search(S("HIT", filters=FileFilter(paths=["long.js"])))
    ex = svc.read_excerpts([ExcerptRequest("long.js", match_id=r.matches[0].match_id, context_lines=1)]).excerpts[0]
    assert "long_line" in ex.truncated and len(ex.text.splitlines()[0]) == 500 and ex.verification == "verified"
    assert ex.verification_detail[0]["checks"]["line_number"] == "unchecked"
    r2 = svc.search(S("THE_END"))
    x = svc.read_excerpts([ExcerptRequest("big.txt", match_id=r2.matches[0].match_id, context_lines=2)])
    e = x.excerpts[0]  # seeking from the offset: the 1 KB scan cap is irrelevant
    assert (e.start_line, e.end_line) == (199_999, 200_001) and e.text.endswith("THE_END")
    assert e.verification == "verified"
    far = svc.read_excerpts([ExcerptRequest("big.txt", start_line=150_000, end_line=150_001)])
    assert far.excerpts == [] and far.failures[0]["code"] == "io_limit"


@requires_rg
def test_excerpt_edge_cases(tmp_path):
    svc = make(tmp_path, {"a.py": "one\ntwo\n", "l1.txt": b"caf\xe9 HIT\n", "img.png": b"x"})
    bad = svc.read_excerpts([ExcerptRequest("a.py", start_line=5, end_line=3),
                             ExcerptRequest("a.py", start_line=10, end_line=12),
                             ExcerptRequest("../a.py", start_line=1, end_line=1),
                             ExcerptRequest("img.png", start_line=1, end_line=1),
                             ExcerptRequest("a.py", match_id="m-nope")])
    assert [f["code"] for f in bad.failures] == ["invalid_range", "invalid_path", "not_eligible", "unknown_match",
                                                 "invalid_range"]
    eof = svc.read_excerpts([ExcerptRequest("a.py", start_line=2, end_line=9)]).excerpts[0]
    assert eof.text == "two" and "eof" in eof.truncated
    r = svc.search(S("HIT"))
    ex = svc.read_excerpts([ExcerptRequest("l1.txt", match_id=r.matches[0].match_id)]).excerpts[0]
    assert ex.encoding_errors and ex.verification == "verified"  # raw-byte comparison, not decoded text


@requires_rg
def test_excerpt_budgets(tmp_path):
    svc = make(tmp_path, {f"f{i}.py": "".join(f"HIT {'z' * 50} {j}\n" for j in range(30)) for i in range(5)},
               max_total_excerpt_chars=1_500, max_chars_per_excerpt=800)
    r = svc.search(S("HIT"))
    ex = svc.read_excerpts([ExcerptRequest(f"f{i}.py", start_line=1, end_line=30) for i in range(5)])
    total = sum(len(x.text) for x in ex.excerpts)
    assert total <= 1_500 and all(len(x.text) <= 800 for x in ex.excerpts)
    assert any(f["code"] == "budget_exhausted" for f in ex.failures) and "excerpt_budget" in ex.truncation_reasons
    assert all(x.est_tokens == (len(x.text) + 3) // 4 for x in ex.excerpts)


# ====================== staleness & revalidation ======================

@requires_rg
def test_changes_after_inventory_and_after_search(tmp_path):
    svc = make(tmp_path, {"a.py": "a\nHIT\nb\n", "b.py": "HIT\n", "c.py": "c\nHIT\n", "gone.py": "HIT\n"})
    (tmp_path / "gone.py").unlink()                       # vanished after inventory
    (tmp_path / "b.py").write_text("new\nHIT\n")          # changed after inventory
    r = svc.search(S("HIT"))
    assert r.coverage.skipped_files == {"missing": 1} and r.status == "incomplete"
    assert r.coverage.changed_since_inventory == 1
    by = {m.path: m for m in r.matches}
    assert by["b.py"].line == 2 and by["b.py"].file_changed_since_inventory

    (tmp_path / "a.py").write_text("inserted\na\nHIT\nb\n")   # after search: HIT moved
    with open(tmp_path / "c.py", "a") as f:                  # after search: append only
        f.write("tail\n")
    os.utime(tmp_path / "c.py", ns=(1, 1))
    ex = svc.read_excerpts([ExcerptRequest(p, match_id=by[p].match_id, context_lines=0) for p in ("a.py", "c.py")])
    v = {x.path: x for x in ex.excerpts}
    assert v["a.py"].verification == "stale"
    assert v["a.py"].verification_detail[0]["checks"]["line_number"] == "mismatch"
    assert v["c.py"].verification == "verified_file_changed"
    (tmp_path / "b.py").unlink()
    gone = svc.read_excerpts([ExcerptRequest("b.py", match_id=by["b.py"].match_id)])
    assert gone.failures[0]["code"] == "revalidation_failed"


@requires_rg
def test_same_size_rewrite_is_stale_not_verified(tmp_path):
    svc = make(tmp_path, {"a.py": "x = 1\nHIT = 2\n"})
    m = svc.search(S("HIT")).matches[0]
    (tmp_path / "a.py").write_text("HIT = 1\nx = 22\n")   # same size, HIT still in excerpt but moved
    x = svc.read_excerpts([ExcerptRequest("a.py", match_id=m.match_id, context_lines=3)]).excerpts[0]
    assert "HIT" in x.text and x.verification == "stale"


@requires_rg
def test_revalidation_is_not_cached(tmp_path):
    svc = make(tmp_path, {"pkg/m.py": "HIT\n", "other/m.py": "HIT\n"})
    assert svc.search(S("HIT", filters=FileFilter(directories=["pkg"]))).status == "ok"
    shutil.rmtree(tmp_path / "pkg")
    try:
        if sys.platform == "win32":
            import _winapi
            _winapi.CreateJunction(str(tmp_path / "other"), str(tmp_path / "pkg"))
        else:
            os.symlink(tmp_path / "other", tmp_path / "pkg")
    except OSError:
        pytest.skip("cannot create link")
    r = svc.search(S("HIT", filters=FileFilter(directories=["pkg"])))
    assert r.matches == [] and r.coverage.skipped_files == {"link_in_path": 1}
    assert svc.read_excerpts([ExcerptRequest("pkg/m.py", start_line=1, end_line=1)]).failures[0]["code"] == \
        "revalidation_failed"


# ====================== cross-cutting ======================

@requires_rg
def test_reuses_inventory_without_rescanning(tmp_path, monkeypatch):
    svc = make(tmp_path, {"a/b.py": "HIT\n", "c.py": "HIT\n"})

    def boom(*a, **k):
        raise AssertionError("repository rescanned")
    monkeypatch.setattr(os, "scandir", boom)
    monkeypatch.setattr(os, "walk", boom)
    monkeypatch.setattr(os, "listdir", boom)
    res = svc.retrieve(S("HIT"))
    assert len(res.search.matches) == 2 and len(res.excerpts.excerpts) == 2


@requires_rg
def test_inventory_truncation_is_reported(tmp_path):
    write_tree(tmp_path, {f"f{i}.py": "HIT\n" for i in range(10)})
    st = run_phase1(str(tmp_path), "x", __import__("scout").Limits(max_files=4))
    r = RetrievalService.from_state(st).search(S("HIT"))
    assert len(r.matches) == 4 and r.status == "incomplete" and not r.coverage.inventory_complete
    assert "inventory_truncated:max_files" in r.coverage.truncation_reasons


@requires_rg
def test_no_modification_no_network_no_llm(tmp_path, monkeypatch):
    svc = make(tmp_path, {"a.py": "HIT\n" * 3, "b/c.ts": "HIT\n"})
    before = snapshot(tmp_path)

    def no_net(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", no_net)
    res = svc.retrieve(S("HIT"))
    assert res.search.status == "ok" and snapshot(tmp_path) == before
    assert not {"openai", "anthropic", "langchain_openai", "langchain_anthropic"} & set(sys.modules)


@requires_rg
def test_evidence_and_compact_context(tmp_path):
    svc = make(tmp_path, {"a.py": "x\ny HIT\n"}, compact_token_budget=1)
    res = svc.retrieve(S("HIT"))
    m = res.search.matches[0]
    ev = m.evidence
    assert (ev.request_id, ev.path, ev.patterns, ev.line, ev.byte_offset, ev.span) == \
        (res.search.request_id, "a.py", ("HIT",), 2, 2, (2, 5))
    assert ev.file_version.size == 8 and m.signals["ranking"] == "heuristic"
    c = res.compact
    json.dumps(c)
    assert c["requests"][0]["matches"][0].startswith(f"{m.match_id} a.py:2:")
    assert c["excerpts"] == [] and c["omitted_excerpts"] == 1  # budget keeps text out of the LLM context
    assert svc.search(S("HIT")).request_id == res.search.request_id  # deterministic ids


@requires_rg
def test_cli_phase2_and_phase1_unchanged(tmp_path):
    write_tree(tmp_path, {"a.py": "HIT\n"})
    cwd = os.path.dirname(os.path.dirname(__file__))
    p2 = subprocess.run([sys.executable, "-m", "scout.retrieval", str(tmp_path), "-e", "HIT"], cwd=cwd,
                        capture_output=True, text=True)
    assert p2.returncode == 0 and json.loads(p2.stdout)["requests"][0]["status"] == "ok"
    p1 = subprocess.run([sys.executable, "-m", "scout", str(tmp_path), "obj"], cwd=cwd, capture_output=True, text=True)
    assert p1.returncode == 0 and json.loads(p1.stdout)["languages"]["primary"] == "Python"


@requires_rg
def test_capped_results_deterministic_under_parallel_rg(tmp_path):
    svc = make(tmp_path, {f"d{i % 9}/f{i:03d}.py": "HIT\n" * 3 for i in range(300)})
    runs = [locs(svc.search(S("HIT", max_returned_matches=50))) for _ in range(5)]
    assert all(r == runs[0] for r in runs) and runs[0] == sorted(runs[0]) and len(runs[0]) == 50
