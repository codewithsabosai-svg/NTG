import json
import os
import socket
import sys

import pytest

import scout.graph as graph
from scout import Limits, run_phase1
from scout.inventory import build_inventory
from scout.repo_fs import BoundaryError, RepoFS

from conftest import snapshot


def paths(inv):
    return {f.path for f in inv.files}


def skipped(inv):
    return {s.path: s.reason for s in inv.skipped}


# ---------- inventory ----------

def test_empty_repository(tree):
    root = tree({})
    st = run_phase1(str(root), "anything")
    c = st["context"]["compact"]
    assert c["coverage"]["files_inventoried"] == 0
    assert c["languages"]["primary"] is None
    assert c["structure"]["type"] == "no_manifest"
    assert st["errors"] == []


def test_ignore_rules_exclusions_and_sensitive(tree):
    root = tree({
        ".gitignore": "*.log\n!keep.log\ngen/\n",
        "a.py": "x=1", "debug.log": "", "keep.log": "", "gen/out.py": "",
        "sub/.gitignore": "local.txt\n", "sub/local.txt": "", "sub/other.txt": "",
        "node_modules/x/index.js": "", ".env": "SECRET=1", ".env.example": "A=", "key.pem": "",
        "img.png": b"\x89PNG", "src/__pycache__/a.pyc": b"\0",
    })
    inv = build_inventory(str(root), Limits())
    s = skipped(inv)
    assert {"a.py", "keep.log", "sub/other.txt", ".env.example", ".gitignore"} <= paths(inv)
    assert s["debug.log"] == "ignored" and s["gen"] == "ignored" and s["sub/local.txt"] == "ignored"
    assert s["node_modules"] == "excluded_dir" and s["src/__pycache__"] == "excluded_dir"
    assert s[".env"] == "sensitive" and s["key.pem"] == "sensitive"
    assert s["img.png"] == "binary"


def test_extra_excludes(tree):
    root = tree({"a.py": "", "fixtures/big.json": "{}"})
    inv = build_inventory(str(root), Limits(extra_excludes=["fixtures/"]))
    assert paths(inv) == {"a.py"}


def test_git_detection_reads_head_without_git_binary(tree):
    root = tree({".git/HEAD": "ref: refs/heads/main\n", ".git/refs/heads/main": "abc123\n",
                 ".git/info/exclude": "secret_notes.md\n", "secret_notes.md": "", "a.go": "package a"})
    inv = build_inventory(str(root), Limits())
    assert inv.is_git and inv.git["branch"] == "main" and inv.git["head"] == "abc123"
    assert skipped(inv)["secret_notes.md"] == "ignored"
    assert ".git/HEAD" not in paths(inv)


def test_git_packed_refs(tree):
    root = tree({".git/HEAD": "ref: refs/heads/dev\n", ".git/packed-refs": "# pack\nfff000 refs/heads/dev\n"})
    assert build_inventory(str(root), Limits()).git["head"] == "fff000"


def test_non_git(tree):
    inv = build_inventory(str(tree({"a.py": ""})), Limits())
    assert not inv.is_git and inv.git == {}


def test_large_repo_truncation(tree):
    root = tree({f"d{i % 10}/f{i}.py": "" for i in range(300)})
    st = run_phase1(str(root), "x", Limits(max_files=50))
    inv = st["inventory"]
    assert len(inv.files) == 50 and inv.truncated and inv.truncation_reason == "max_files"
    assert any("truncated" in l for l in st["context"]["compact"]["limitations"])


def test_depth_limit(tree):
    root = tree({"a/b/c/d/e.py": ""})
    inv = build_inventory(str(root), Limits(max_depth=2))
    assert inv.truncated and skipped(inv)["a/b/c"] == "depth_limit"


def test_timeout_is_reported(tree):
    root = tree({f"f{i}.py": "" for i in range(20)})
    inv = build_inventory(str(root), Limits(timeout_seconds=0))
    assert inv.truncated and inv.truncation_reason == "timeout"


def test_deterministic_inventory(tree):
    root = tree({"b/x.py": "1", "a/y.rs": "22", "c.md": ""})
    a, b = build_inventory(str(root), Limits()), build_inventory(str(root), Limits())
    assert a.fingerprint == b.fingerprint and [f.path for f in a.files] == ["a/y.rs", "b/x.py", "c.md"]


def test_symlinks_are_not_followed(tree, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (outside / "leak.py").write_text("secret")
    root = tree({"a.py": "", "inner/b.py": ""})
    try:
        os.symlink(outside, root / "escape", target_is_directory=True)
        os.symlink(root / "inner", root / "loop", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted on this system")
    inv = build_inventory(str(root), Limits())
    s = skipped(inv)
    assert s["escape"] == "symlink_outside_boundary" and s["loop"] == "symlink"
    assert not any("leak" in p for p in paths(inv))


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are Windows-only")
def test_junction_not_followed(tree, tmp_path_factory):
    import _winapi
    outside = tmp_path_factory.mktemp("outside_j")
    (outside / "leak.py").write_text("secret")
    root = tree({"a.py": ""})
    _winapi.CreateJunction(str(outside), str(root / "jn"))
    inv = build_inventory(str(root), Limits())
    assert skipped(inv)["jn"] == "junction_outside_boundary"
    assert paths(inv) == {"a.py"}


def test_repo_fs_boundary(tree):
    fs = RepoFS(tree({"a.txt": "hello"}))
    assert fs.read_bytes("a.txt", 3) == b"hel"
    with pytest.raises(BoundaryError):
        fs.read_bytes("../outside", 10)


# ---------- mission ----------

def test_inaccessible_path_short_circuits(tmp_path):
    st = run_phase1(str(tmp_path / "missing"), "x")
    assert not st["mission"].valid
    assert "inventory" not in st and st["errors"][0]["node"] == "initialize_mission"
    assert st["context"]["compact"]["errors"]


def test_file_path_rejected(tree):
    root = tree({"a.py": ""})
    assert not run_phase1(str(root / "a.py"), "x")["mission"].valid


def test_mission_preserves_objective_and_normalizes(tree):
    root = tree({"a.py": ""})
    st = run_phase1(str(root / "." / "sub" / ".."), "  Find the auth flow  ")
    m = st["mission"]
    assert m.objective == "  Find the auth flow  " and m.repo_path == str(root.resolve()) and m.read_only


# ---------- languages ----------

def test_single_language(tree):
    st = run_phase1(str(tree({"main.go": "package main", "go.mod": "module ex.com/a\n\ngo 1.22\n"})), "x")
    langs = st["languages"]
    assert langs.primary == "Go" and langs.secondary == []
    assert st["manifests"].manifests[0].metadata["name"] == "ex.com/a"


def test_multi_language_kinds_and_unknown(tree):
    root = tree({
        "app.py": "x" * 500, "web/app.ts": "y" * 300, "web/style.css": "a{}", "README.md": "#",
        "conf.yaml": "a: 1", "data.weird": "?", "bin/tool": "#!/usr/bin/env python3\nprint(1)",
        "bin/run": "#!/bin/bash\necho", "blob": b"\x00\x01\x02", "inc/x.h": "", "src/y.cpp": "",
        "m/a.m": "#import <Foundation/Foundation.h>\n@interface X : NSObject\n@end\n",
        "m/b.m": "function y = f(x)\n  y = x;\nend\n", "m/c.m": "", "Dockerfile": "FROM x",
        "go.mod": "module example.com/x\n",
    })
    langs = run_phase1(str(root), "x", Limits(content_classifier=False))["languages"]
    by = {s.language: s for s in langs.stats}
    method = lambda lang: {e.method.split(":")[0] for e in by[lang].evidence}  # "content_score:1.00" -> method
    assert langs.primary == "Python" and "TypeScript" in langs.secondary
    # kinds come from the Pygments lexer category, not a hand-written table
    assert (by["CSS"].kind, by["Markdown"].kind, by["YAML"].kind, by["Docker"].kind) == \
        ("markup", "documentation", "data", "config")
    assert method("Docker") == {"filename_match"} and method("TypeScript") == {"extension_map"}
    assert by["Bash"].files == 1 and by["Python"].files == 2 and "shebang" in method("Python")
    assert by["C++"].files == 2 and "repo_context" in method("C++")  # empty .h: no content signal, C++ in repo
    assert by["Objective-C"].files == 1 and by["Matlab"].files == 1 and method("Matlab") == {"content_score"}
    assert by["go dependency"].kind == "config" and method("go dependency") == {"manifest_rule"}  # not Modula-2
    assert langs.unknown == {".m": 1, ".weird": 1, "binary-content": 1}  # empty .m: unresolved, not guessed
    amb = {a["ext"]: a for a in langs.ambiguous}
    assert set(amb) >= {".h", ".m"} and "Objective-C" in amb[".m"]["candidates"]
    assert amb[".m"]["methods"] == {"ambiguous_unresolved": 1, "content_score": 2}
    assert langs.aliases["Python"][:2] == ["python", "py"] and langs.detectors["magika"] is None
    assert all(s.evidence for s in langs.stats)


def test_content_classifier_layer(tree):
    pytest.importorskip("magika")
    root = tree({"tool": "import os\nimport sys\n\ndef main():\n    for p in sys.argv[1:]:\n"
                         "        print(os.path.basename(p))\n\nif __name__ == '__main__':\n    main()\n",
                 "LICENSE": "MIT License\n\nPermission is hereby granted, free of charge, to any person obtaining a copy\n"})
    langs = run_phase1(str(root), "x")["languages"]
    assert langs.by_file["tool"] == ("Python", "programming")  # no extension, no shebang: content model
    ev = next(e for s in langs.stats if s.language == "Python" for e in s.evidence)
    assert ev.method.startswith("content_classifier:") and float(ev.method.split(":")[1]) >= 0.75
    assert langs.detectors["magika"] and langs.by_file["LICENSE"][1] == "documentation"


# ---------- manifests / structure ----------

def test_monorepo_workspaces(tree):
    root = tree({
        "package.json": json.dumps({"name": "root", "private": True, "workspaces": ["packages/*"]}),
        "pnpm-lock.yaml": "", "packages/ui/package.json": json.dumps({"name": "ui", "dependencies": {"react": "18"}}),
        "packages/ui/index.tsx": "", "packages/api/package.json": json.dumps({"name": "api", "dependencies": {"express": "4"}}),
        "packages/api/index.ts": "", "services/ml/pyproject.toml": '[project]\nname="ml"\ndependencies=["fastapi>=0.1"]\n',
        "services/ml/app.py": "",
    })
    st = run_phase1(str(root), "x")
    m = st["manifests"]
    assert {r["path"] for r in m.project_roots} == {".", "packages/ui", "packages/api", "services/ml"}
    assert m.ecosystems == ["node", "python"]
    fws = {f["name"]: f for f in m.frameworks}
    assert set(fws) == {"React", "Express", "FastAPI"} and all(f["confidence"] == "inferred" for f in fws.values())
    assert fws["React"]["evidence"][0].path == "packages/ui/package.json"
    assert st["context"]["compact"]["structure"]["type"] == "monorepo"
    lock = next(x for x in m.manifests if x.path == "pnpm-lock.yaml")
    assert lock.kind == "lockfile" and lock.project_root == "."
    containers = {c["path"] for c in st["directories"].container_dirs}
    assert containers == {"packages"}


def test_nested_projects_without_workspace(tree):
    root = tree({"Cargo.toml": '[package]\nname="core"\n', "src/lib.rs": "",
                 "tools/cli/go.mod": "module ex.com/cli\n", "tools/cli/main.go": ""})
    c = run_phase1(str(root), "x")["context"]["compact"]
    assert c["structure"]["type"] == "multi_project" and c["structure"]["nested_roots"] == ["tools/cli"]


def test_malformed_and_missing_manifests(tree, tmp_path_factory):
    root = tree({"package.json": "{not json", "pyproject.toml": "[project\nname=", "go.mod": "garbage",
                 "a.js": ""})
    st = run_phase1(str(root), "x")
    m = {x.path: x for x in st["manifests"].manifests}
    assert all(m[p].parse_error for p in ("package.json", "pyproject.toml", "go.mod"))
    assert st["errors"] == []  # malformed manifests are findings, not node failures
    assert sum("manifest" in w for w in st["warnings"]) == 3
    assert st["context"]["compact"]["coverage"]["manifests_parse_failed"] == 3

    other = tmp_path_factory.mktemp("nomanifest")
    (other / "only.py").write_text("")
    st2 = run_phase1(str(other), "x")
    assert st2["manifests"].manifests == [] and st2["context"]["compact"]["structure"]["type"] == "no_manifest"


def test_oversized_manifest_not_parsed(tree):
    root = tree({"package.json": json.dumps({"name": "x", "description": "y" * 2000})})
    m = run_phase1(str(root), "x", Limits(max_manifest_bytes=100))["manifests"].manifests[0]
    assert "exceeds" in m.parse_error and m.metadata == {}


# ---------- cross-cutting guarantees ----------

def test_discovery_nodes_reuse_inventory(tree, monkeypatch):
    root = tree({"a.py": "", "b/package.json": "{}", "b/c.js": ""})
    calls = []
    real = graph.build_inventory

    def once(*a, **k):
        calls.append(1)
        inv = real(*a, **k)
        def boom(*_a, **_k):
            raise AssertionError("rescan after inventory")
        monkeypatch.setattr(os, "scandir", boom)
        monkeypatch.setattr(os, "walk", boom)
        monkeypatch.setattr(os, "listdir", boom)
        return inv

    monkeypatch.setattr(graph, "build_inventory", once)
    st = run_phase1(str(root), "x")
    assert calls == [1] and st["errors"] == []
    assert st["languages"].primary == "JavaScript" or st["languages"].primary == "Python"


def test_no_modification_no_network_no_llm(tree, monkeypatch):
    root = tree({"a.py": "print(1)", "package.json": '{"name":"a"}', "x/y.rs": "fn main(){}"})
    before = snapshot(root)

    def no_net(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", no_net)
    st = run_phase1(str(root), "x")
    assert snapshot(root) == before
    assert st["errors"] == []
    assert not {"openai", "anthropic", "langchain_openai", "langchain_anthropic"} & set(sys.modules)


def test_node_failure_yields_partial_results(tree, monkeypatch):
    root = tree({"a.py": "", "pyproject.toml": '[project]\nname="a"\n'})

    def broken(*a, **k):
        raise RuntimeError("detector crashed")
    monkeypatch.setattr(graph, "detect_languages", broken)
    st = run_phase1(str(root), "x")
    assert st["errors"] == [{"node": "detect_languages", "error": "RuntimeError: detector crashed"}]
    c = st["context"]["compact"]
    assert c["languages"] is None and c["ecosystems"] == ["python"]
    assert "languages unavailable (node failed)" in c["limitations"]


def test_context_is_json_and_compact_is_bounded(tree):
    root = tree({f"pkg{i}/package.json": json.dumps({"name": f"p{i}"}) for i in range(40)})
    ctx = run_phase1(str(root), "x", Limits(compact_list_limit=5))["context"]
    json.dumps(ctx)
    c = ctx["compact"]
    assert len(c["project_roots"]) == 6 and c["project_roots"][-1] == "... 35 more"
    assert c["tree"]["more_dirs"] == 35
    assert "inventory" not in c and ctx["internal"]["inventory"]["files"]
    assert ctx["internal"]["evidence"] and all({"path", "method"} <= e.keys() for e in ctx["internal"]["evidence"])
