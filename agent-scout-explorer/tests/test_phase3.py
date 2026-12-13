import json
import os
import shutil
import socket
import subprocess
import sys

import pytest

import scout.structure.index as index_mod
from scout import run_phase1
from scout.structure import CodeIndex, StructureLimits

from conftest import snapshot, write_tree

requires_rg = pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep (rg) not installed: reference tests skipped")


def build(tmp_path, files, **kw):
    write_tree(tmp_path, files)
    idx = CodeIndex.from_state(run_phase1(str(tmp_path), "phase3"), **kw)
    idx.build()
    return idx


def names(idx, path):
    return [(s.kind, s.qualified_name) for s in idx.outline(path)]


def edge(idx, path, module):
    return next(e for e in idx.dependencies(path) if e.module == module)


PY_APP = {
    "pyproject.toml": '[project]\nname="app"\ndependencies=["requests>=2", "PyYAML"]\n',
    "src/app/__init__.py": "from .server import Server\n",
    "src/app/server.py": (
        "import os\nimport requests as rq\nimport yaml\nimport numpy\nfrom .util import helper, other as o\n"
        "from . import util\nfrom app.models.user import User\nfrom .missing import nope\n\n"
        "class Server:\n    def start(self):\n        helper()\n        self._stop()\n\n"
        "    def _stop(self):\n        pass\n\n    class Config:\n        def load(self):\n            return User()\n\n"
        "def main():\n    Server().start()\n"),
    "src/app/util.py": "def helper():\n    return 1\n\ndef other():\n    helper()\n",
    "src/app/models/__init__.py": "",
    "src/app/models/user.py": "class User:\n    pass\n",
    "scripts/run.py": "from app import Server\n\nServer().start()  # Server in comment\nprint('Server')\n",
}


# ====================== Day 3: extraction ======================

def test_python_symbols_imports_calls(tmp_path):
    idx = build(tmp_path, PY_APP)
    assert names(idx, "src/app/server.py") == [
        ("class", "Server"), ("method", "Server.start"), ("method", "Server._stop"),
        ("class", "Server.Config"), ("method", "Server.Config.load"), ("function", "main")]
    syms = {s.qualified_name: s for s in idx.outline("src/app/server.py")}
    assert syms["Server.start"].parent_id == syms["Server"].symbol_id
    assert syms["Server"].exported is None and syms["Server._stop"].exported is False  # no export syntax: None
    assert syms["Server.start"].signature == "def start(self):"
    imps = {i.module: i for i in idx.files["src/app/server.py"].imports}
    assert imps["requests"].aliases == ["rq"] and imps[".util"].names == ["helper", "other"]
    assert imps[".util"].aliases == ["o"] and imps["."].names == ["util"]
    calls = [(c.name, idx.symbol(c.caller_id).qualified_name if c.caller_id else None)
             for c in idx.files["src/app/server.py"].calls]
    assert calls == [("helper", "Server.start"), ("_stop", "Server.start"), ("User", "Server.Config.load"),
                     ("Server", "main"), ("start", "main")]


def test_locations_are_byte_exact(tmp_path):
    files = {**PY_APP, "web/a.ts": "export class Café {\n  run(): void {}\n}\nexport const f = () => 1;\n",
             "x/m.go": "package x\n\nfunc (s *Srv) Do() {}\n", "r/lib.rs": "pub fn ünï() {}\n"}
    idx = build(tmp_path, files)
    checked = 0
    for st in idx.files.values():
        data = (tmp_path / st.path).read_bytes()
        for s in st.symbols:
            n = s.name_location
            assert data[n.start_byte:n.end_byte].decode() == s.name
            assert data[s.location.start_byte:s.location.end_byte].decode().startswith(s.signature)
            lines = data.split(b"\n")
            assert lines[n.start_line - 1][n.start_col:n.end_col].decode() == s.name  # 1-based line, byte col
            checked += 1
    assert checked >= 12


def test_js_ts_extraction(tmp_path):
    idx = build(tmp_path, {
        "a.js": "import React, { useState } from 'react';\nimport * as api from './api';\nconst fs = require('fs');\n"
                "export class App { render() { return api.get(); } }\nexport const go = () => fetch('/x');\n"
                "function local() { return new App(); }\n",
        "api.js": "export function get() {}\n",
        "b.ts": "import { Thing } from './thing';\nexport interface Props { a: string; go(): void }\n"
                "export type Id = string;\nenum Color { Red }\nexport abstract class Base { abstract run(): void; }\n",
        "c.tsx": "export function View() { return <div/>; }\n",
    })
    assert names(idx, "a.js") == [("class", "App"), ("method", "App.render"), ("function", "go"), ("function", "local")]
    assert [s.exported for s in idx.outline("a.js")] == [True, True, True, False]
    assert {(i.module, tuple(i.names), tuple(i.aliases)) for i in idx.files["a.js"].imports} == {
        ("react", ("React", "useState"), ()), ("./api", (), ("api",)), ("fs", (), ())}
    assert names(idx, "b.ts") == [("interface", "Props"), ("method", "Props.go"), ("type", "Id"), ("enum", "Color"),
                                  ("class", "Base"), ("method", "Base.run")]
    assert idx.files["c.tsx"].language == "tsx" and names(idx, "c.tsx") == [("function", "View")]


def test_go_rust_java_extraction(tmp_path):
    idx = build(tmp_path, {
        "go.mod": "module example.com/app\n\ngo 1.22\n",
        "main.go": 'package main\nimport (\n  "fmt"\n  srv "example.com/app/server"\n)\ntype S struct{}\n'
                   "type I interface{ Get() }\nfunc (s *S) Start() { fmt.Println(); srv.Run() }\nfunc main() {}\n",
        "server/s.go": "package server\nfunc Run() {}\n",
        "Cargo.toml": '[package]\nname="c"\n[dependencies]\nserde="1"\n',
        "src/lib.rs": "use crate::db::Pool;\nuse std::fmt;\nuse serde::Serialize;\npub struct Server {}\n"
                      "pub trait H { fn h(&self); }\nimpl Server { pub fn start(&self) { connect(); } }\nfn connect() {}\n",
        "src/db.rs": "pub struct Pool;\n",
        "j/com/acme/Svc.java": "package com.acme;\nimport java.util.List;\nimport com.acme.db.Repo;\n"
                               "public class Svc { public Svc() {} void run() { new Repo(); } }\n",
        "j/com/acme/db/Repo.java": "package com.acme.db;\npublic class Repo {}\n",
    })
    assert names(idx, "main.go") == [("struct", "S"), ("interface", "I"), ("method", "S.Start"), ("function", "main")]
    assert names(idx, "src/lib.rs") == [("struct", "Server"), ("trait", "H"), ("method", "H.h"),
                                        ("method", "Server.start"), ("function", "connect")]
    assert [s.exported for s in idx.outline("src/lib.rs")] == [True, True, None, True, None]  # no `pub`: unknown, not private
    assert names(idx, "j/com/acme/Svc.java") == [("class", "Svc"), ("method", "Svc.Svc"), ("method", "Svc.run")]
    # dependency resolution per ecosystem
    assert (edge(idx, "main.go", "example.com/app/server").kind, edge(idx, "main.go", "example.com/app/server").target) \
        == ("internal", "server")
    assert edge(idx, "main.go", "fmt").kind == "external"  # standard libraries: external, undeclared
    assert edge(idx, "src/lib.rs", "crate::db::Pool").target == "src/db.rs"
    assert edge(idx, "src/lib.rs", "std::fmt").kind == "external"
    e = edge(idx, "src/lib.rs", "serde::Serialize")
    assert (e.kind, e.package, e.declared) == ("external", "serde", True)
    assert edge(idx, "j/com/acme/Svc.java", "com.acme.db.Repo").target == "j/com/acme/db/Repo.java"
    assert edge(idx, "j/com/acme/Svc.java", "java.util.List").kind == "external"
    assert [d.source for d in idx.dependents("server/s.go")] == ["main.go"]  # package-directory edge


def test_parse_errors_unsupported_too_large_timeout(tmp_path):
    files = {"bad.py": "def ok():\n    pass\n\ndef broken(:\n    x = = 1\n\nclass Fine:\n    pass\n",
             "a.abap": "WRITE 'x'.\n", "a.rb": "def x; end\n", "big.py": "x = 1\n" * 2000, "huge.py": "def f():\n    return [1,2,3]\n" * 40_000}
    idx = build(tmp_path, files, limits=StructureLimits(max_file_bytes=1_500_000, parse_timeout_ms=1))
    st = idx.files["bad.py"]
    assert st.status == "partial" and st.error_nodes >= 1 and ("function", "ok") in names(idx, "bad.py")
    assert idx.stats.by_status["unsupported"] == 1 and "a.abap" not in idx.files  # programming, no grammar
    assert ("method", "x") in names(idx, "a.rb")  # no curated query: the grammar's own tags.scm
    assert idx.files["huge.py"].status == "timeout"
    idx2 = build(tmp_path, {}, limits=StructureLimits(max_file_bytes=10_000))
    assert idx2.files["big.py"].status == "too_large" and idx2.files["big.py"].symbols == []
    assert idx2.files["bad.py"].status == "partial"


def test_grammar_missing_is_reported(tmp_path, monkeypatch):
    real = index_mod.load
    monkeypatch.setattr(index_mod, "load", lambda k: None if k == "go" else real(k))
    idx = build(tmp_path, {"m.go": "package m\nfunc F() {}\n", "a.py": "def f(): pass\n"})
    assert idx.files["m.go"].status == "grammar_missing" and idx.files["a.py"].status == "ok"


def test_max_files_truncation(tmp_path):
    idx = build(tmp_path, {f"m{i}.py": "def f(): pass\n" for i in range(10)}, limits=StructureLimits(max_files=3))
    assert idx.stats.truncated and idx.stats.truncation_reason == "max_files" and len(idx.files) == 3


# ====================== Day 4: lookup, dependencies, calls ======================

def test_symbol_lookup(tmp_path):
    idx = build(tmp_path, PY_APP)
    assert [s.path for s in idx.find_symbols("helper")] == ["src/app/util.py"]
    assert [s.qualified_name for s in idx.find_symbols("Server.Config.load")] == ["Server.Config.load"]
    assert {s.name for s in idx.find_symbols("ser", match="prefix", case_sensitive=False)} == {"Server"}
    assert {s.name for s in idx.find_symbols("o", match="contains", kind="function")} == {"other"}
    assert [s.qualified_name for s in idx.find_symbols(kind="class", path="src/app/models")] == ["User"]
    assert "Server._stop" not in {s.qualified_name for s in idx.find_symbols(exported=True)}
    assert idx.symbol_at("src/app/server.py", 20).qualified_name == "Server.Config.load"
    assert idx.find_symbols("nothing_here") == []


def test_python_dependency_resolution(tmp_path):
    idx = build(tmp_path, PY_APP)
    e = {i.module: i for i in idx.dependencies("src/app/server.py")}
    assert (e["os"].kind, e["os"].package, e["os"].declared) == ("external", "os", False)
    assert (e["requests"].kind, e["requests"].declared) == ("external", True)
    assert (e["yaml"].kind, e["yaml"].declared) == ("external", False)  # PyYAML: import name differs (documented)
    assert (e["numpy"].kind, e["numpy"].declared) == ("external", False)
    assert e[".util"].target == "src/app/util.py" and e["."].target == "src/app/util.py"
    assert e["app.models.user"].target == "src/app/models/user.py"  # src-layout root
    assert e[".missing"].kind == "unresolved"
    assert edge(idx, "scripts/run.py", "app").target == "src/app"  # package directory
    assert {d.source for d in idx.dependents("src/app/util.py")} == {"src/app/server.py"}
    g = idx.dependency_graph()
    assert {"source": "src/app/server.py", "target": "src/app/util.py", "imports": 2} in g["edges"]
    ext = {p["package"]: p for p in idx.external_packages()}
    assert ext["requests"]["importers"] == ["src/app/server.py"] and ext["os"]["kind"] == "external"


def test_js_dependency_resolution(tmp_path):
    idx = build(tmp_path, {
        "package.json": json.dumps({"name": "root", "workspaces": ["packages/*"], "dependencies": {"react": "18"}}),
        "packages/ui/package.json": json.dumps({"name": "@acme/ui"}),
        "packages/ui/index.ts": "export const Button = 1;\n",
        "packages/ui/theme.ts": "export const t = 1;\n",
        "app/main.ts": "import React from 'react';\nimport { Button } from '@acme/ui';\nimport { t } from '@acme/ui/theme';\n"
                       "import { h } from './lib/helpers.js';\nimport cfg from './config';\nimport fs from 'node:fs';\n"
                       "import path from 'path';\nimport x from 'lodash';\nimport y from '../../outside';\nimport z from './gone';\n",
        "app/lib/helpers.ts": "export function h() {}\n",
        "app/config/index.ts": "export default {};\n",
    })
    e = {i.module: i for i in idx.dependencies("app/main.ts")}
    assert (e["react"].kind, e["react"].declared) == ("external", True)
    assert (e["@acme/ui"].kind, e["@acme/ui"].target) == ("internal", "packages/ui")
    assert e["@acme/ui/theme"].target == "packages/ui/theme.ts"
    assert e["./lib/helpers.js"].target == "app/lib/helpers.ts"  # TS ".js" specifier -> .ts source
    assert e["./config"].target == "app/config"  # a directory import targets the directory
    assert e["node:fs"].kind == "external" and e["path"].kind == "external"
    assert (e["lodash"].kind, e["lodash"].declared) == ("external", False)
    assert e["../../outside"].method == "relative_outside_repo" and e["./gone"].kind == "unresolved"


def test_callers_and_callees(tmp_path):
    idx = build(tmp_path, {**PY_APP, "other/dup.py": "def helper():\n    pass\n"})
    helper = next(s for s in idx.find_symbols("helper") if s.path == "src/app/util.py")
    callers = [(c["call"].path, c["caller"].qualified_name if c["caller"] else None, c["confidence"])
               for c in idx.callers(helper.symbol_id)]
    assert callers == [("src/app/util.py", "other", "same_file"), ("src/app/server.py", "Server.start", "import_linked")]
    start = idx.find_symbols("Server.start")[0]
    callees = {c["call"].name: c for c in idx.callees(start.symbol_id)}
    assert [s.path for s in callees["helper"]["candidates"]] == ["src/app/util.py"]  # import beats the other helper
    assert callees["helper"]["confidence"] == "import_linked" and not callees["helper"]["ambiguous"]
    assert callees["_stop"]["confidence"] == "same_file"


def test_symbol_ids_stable_across_unrelated_edits(tmp_path):
    idx = build(tmp_path, PY_APP)
    before = {s.qualified_name: s.symbol_id for s in idx.outline("src/app/server.py")}
    p = tmp_path / "src/app/server.py"
    p.write_text("# new header line\n" + p.read_text())
    idx.update(run_phase1(str(tmp_path), "x"))
    after = {s.qualified_name: (s.symbol_id, s.location.start_line) for s in idx.outline("src/app/server.py")}
    assert {k: v[0] for k, v in after.items()} == before and after["Server"][1] == 11


# ====================== incremental index & cache ======================

def test_incremental_update(tmp_path):
    idx = build(tmp_path, PY_APP)
    n = len(idx.files)
    assert idx.stats.parsed == n
    assert idx.update().parsed == 0 and idx.stats.reused == n  # nothing changed: nothing re-read or re-parsed

    (tmp_path / "src/app/util.py").write_text("def helper():\n    return 2\n")       # content change
    os.utime(tmp_path / "src/app/models/user.py", ns=(10**18, 10**18))                 # metadata-only change
    s = idx.update()
    assert (s.parsed, s.rehashed_unchanged, s.reused) == (1, 1, n - 2)
    assert [x.name for x in idx.outline("src/app/util.py")] == ["helper"]

    (tmp_path / "src/app/util.py").unlink()                                            # deletion + new file
    (tmp_path / "src/app/missing.py").write_text("nope = 1\n")
    s = idx.update(run_phase1(str(tmp_path), "x"))
    assert (s.removed, s.parsed) == (1, 1) and "src/app/util.py" not in idx.files
    assert edge(idx, "src/app/server.py", ".missing").target == "src/app/missing.py"  # old import now resolves
    assert edge(idx, "src/app/server.py", ".util").kind == "unresolved"
    assert idx.find_symbols("helper") == []


def test_persistent_cache(tmp_path, tmp_path_factory):
    repo = tmp_path / "repo"
    cache = tmp_path_factory.mktemp("cache") / "idx.json"
    write_tree(repo, PY_APP)
    state = run_phase1(str(repo), "x")
    first = CodeIndex.from_state(state, cache_path=cache)
    first.build()
    assert cache.is_file()
    second = CodeIndex.from_state(state, cache_path=cache)
    s = second.build()
    assert second.parse_count == 0 and s.reused == len(first.files)
    assert [x.symbol_id for x in second.find_symbols("Server")] == [x.symbol_id for x in first.find_symbols("Server")]

    d = json.loads(cache.read_text())  # an extractor/grammar change invalidates entries
    d["files"][0]["grammar_fp"] = "old"
    cache.write_text(json.dumps(d))
    third = CodeIndex.from_state(state, cache_path=cache)
    assert third.build().parsed == 1

    cache.write_text("{corrupt")
    fourth = CodeIndex.from_state(state, cache_path=cache)
    assert any("cache ignored" in w for w in fourth.warnings) and fourth.build().parsed == len(first.files)

    other = tmp_path / "other"
    write_tree(other, {"a.py": "x = 1\n"})
    fifth = CodeIndex.from_state(run_phase1(str(other), "x"), cache_path=cache)
    assert any("different schema or repository root" in w for w in fifth.warnings)

    with pytest.raises(ValueError):
        CodeIndex.from_state(state, cache_path=repo / ".scout-cache.json")


# ====================== references (ripgrep + Tree-sitter) ======================

@requires_rg
def test_references_filter_comments_strings_and_link(tmp_path):
    idx = build(tmp_path, {**PY_APP, "README.md": "Server docs\n", "other/x.py": "Server = None  # unrelated Server\n"})
    server = idx.find_symbols("Server", kind="class")[0]
    r = idx.find_references(symbol_id=server.symbol_id)
    got = {(x.path, x.line, x.kind, x.confidence) for x in r.references}
    assert ("src/app/__init__.py", 1, "import", "import_linked") in got
    assert ("scripts/run.py", 1, "import", "import_linked") in got
    assert ("scripts/run.py", 3, "call", "import_linked")  # `from app import Server` reaches src/app in got
    assert ("src/app/server.py", 23, "call", "same_file") in got
    assert ("other/x.py", 1, "definition", "name_only")  # tags.scm: module constant in got
    assert ("README.md", 1, "identifier", "textual") in got
    assert r.excluded == {"comment": 2, "self_definition": 1, "string": 1}
    assert r.search_status == "ok" and not r.truncated


@requires_rg
def test_reference_kinds_across_languages(tmp_path):
    idx = build(tmp_path, {
        "a.ts": "import { load } from './b';\nconst s = `${load()}`;\nconst t = 'load';\nobj.load;\nload();\n",
        "b.ts": "export function load() {}\n",
        "m.go": "package m\n// load here\nfunc f() { x.load(); s := \"load\" }\n",
    })
    sym = idx.find_symbols("load")[0]
    r = idx.find_references(symbol_id=sym.symbol_id)
    kinds = sorted((x.path, x.line, x.kind) for x in r.references)
    assert kinds == [("a.ts", 1, "import"), ("a.ts", 2, "call"), ("a.ts", 4, "attribute"), ("a.ts", 5, "call"),
                     ("m.go", 3, "call")]
    assert r.excluded == {"comment": 1, "self_definition": 1, "string": 2}


def test_reference_name_validation(tmp_path):
    idx = build(tmp_path, {"a.py": "x = 1\n"})
    for bad in ("", "a b", "--pre=x", "a.b", "x(y"):
        with pytest.raises(ValueError):
            idx.find_references(bad)


# ====================== cross-cutting ======================

def test_no_rescan_no_writes_no_network_no_llm(tmp_path, monkeypatch, tmp_path_factory):
    write_tree(tmp_path, PY_APP)
    state = run_phase1(str(tmp_path), "x")
    before = snapshot(tmp_path)
    cache = tmp_path_factory.mktemp("c") / "i.json"

    def boom(*a, **k):
        raise AssertionError("forbidden")
    monkeypatch.setattr(os, "scandir", boom)
    monkeypatch.setattr(os, "walk", boom)
    monkeypatch.setattr(socket.socket, "connect", boom)
    idx = CodeIndex.from_state(state, cache_path=cache)
    idx.build()
    idx.update()
    if shutil.which("rg"):
        idx.find_references("helper")
    monkeypatch.undo()  # snapshot itself walks the tree
    assert snapshot(tmp_path) == before
    assert not {"openai", "anthropic", "langchain_openai", "langchain_anthropic"} & set(sys.modules)


def test_compact_is_bounded_and_json(tmp_path):
    idx = build(tmp_path, {f"m{i}.py": f"def f{i}(): pass\nimport requests\n" for i in range(60)},
                limits=StructureLimits(compact_limit=5))
    c = idx.compact()
    json.dumps(c)
    assert len(c["top_level_public"]) == 5 and c["omitted_public"] == 55
    assert c["symbols_by_kind"] == {"function": 60} and c["external_packages"] == ["requests (undeclared)"]


def test_cli(tmp_path):
    write_tree(tmp_path, PY_APP)
    cwd = os.path.dirname(os.path.dirname(__file__))
    run = lambda *a: subprocess.run([sys.executable, "-m", "scout.structure", str(tmp_path), *a], cwd=cwd,
                                    capture_output=True, text=True)
    p = run()
    assert p.returncode == 0 and json.loads(p.stdout)["symbols_by_kind"]["method"] == 3
    p = run("--symbol", "Server.start", "--outline", "src/app/util.py", "--deps", "src/app/util.py")
    d = json.loads(p.stdout)
    assert d["symbols"][0]["qualified_name"] == "Server.start" and d["outline"] == ["1-2 function helper",
                                                                                   "4-5 function other"]
    assert d["dependents"][0]["source"] == "src/app/server.py"


# ====================== dynamic grammars (no curated query) ======================

def test_tags_scm_languages_symbols_imports_exports(tmp_path):
    pytest.importorskip("tree_sitter_language_pack")
    idx = build(tmp_path, {
        "src/Svc.cs": "using System.Text;\nusing App.Data;\nnamespace App {\n  public class Svc {\n"
                      "    private void Helper() {}\n    public void Run() { Helper(); }\n  }\n}\n",
        "src/main.cpp": '#include <vector>\n#include "util/math.h"\nclass Point { double norm() const; };\nint main() {}\n',
        "src/util/math.h": "double sq(double x);\n",
        "lib/billing.rb": "require_relative './tax'\nmodule Billing\n  class Invoice\n    def total; end\n  end\nend\n",
        "lib/tax.rb": "def rate; end\n",
    })
    used = idx.stats.grammars["used"]
    assert all(set(used[k]["queries"]) <= {"synthesized", "tags.scm"} for k in used) and len(used) == 3
    cs = {s.qualified_name: s for s in idx.outline("src/Svc.cs")}
    assert cs["App.Svc"].kind == "class" and cs["App.Svc"].exported is True
    assert cs["App.Svc.Helper"].kind == "method" and cs["App.Svc.Helper"].exported is False
    assert [i.module for i in idx.files["src/Svc.cs"].imports] == ["System.Text", "App.Data"]
    assert ("class", "Billing.Invoice") in names(idx, "lib/billing.rb") and ("class", "Point") in names(idx, "src/main.cpp")
    deps = {(e.source, e.module): (e.kind, e.target) for e in idx.edges}
    assert deps[("src/main.cpp", "util/math.h")] == ("internal", "src/util/math.h")  # generic path resolution
    assert deps[("lib/billing.rb", "./tax")] == ("internal", "lib/tax.rb")            # extension-less stem
    assert deps[("src/main.cpp", "vector")] == ("external", None)                     # not in repo: external, no target guessed


def test_non_programming_files_not_indexed(tmp_path):
    idx = build(tmp_path, {"a.py": "def f(): pass\n", "c.yaml": "a: 1\n", "r.md": "# t\n", "d.json": "{}"})
    assert set(idx.files) == {"a.py"}


def test_bare_module_names_never_resolve_to_same_named_files(tmp_path):
    # real-repository defect (pydantic): typing.py / v1/json.py shims captured stdlib and third-party imports
    idx = build(tmp_path, {"typing.py": "x = 1\n", "v1/json.py": "y = 1\n", "v1/fields.py": "import json\nfrom typing import Any\n",
                           "core/main.py": "import typing\nimport json\nimport app\nfrom v1 import fields\n",
                           "src/app/__init__.py": "z = 1\n"})
    e = {i.module: i for i in idx.dependencies("core/main.py")}
    assert e["typing"].kind == "external" and e["json"].kind == "external"
    assert e["app"].target == "src/app"                        # a package directory still resolves
    assert e["v1"].target in ("v1", "v1/fields.py")
    assert {x.module: x.kind for x in idx.dependencies("v1/fields.py")} == {"json": "external", "typing": "external"}
