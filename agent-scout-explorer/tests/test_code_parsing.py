import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from code_parsing import ParseError, detect_language, main, node_to_dict, parse_file, parse_source  # noqa: E402

PY = b"import os\n\nclass A:\n    def run(self, x):\n        return x + 1\n"


def find(d, type_):
    """All dict nodes of a type, depth-first."""
    out, stack = [], [d]
    while stack:
        n = stack.pop()
        if n["type"] == type_:
            out.append(n)
        stack.extend(reversed(n.get("children", [])))
    return out


def test_python_ast_shape():
    p = parse_source(PY, "python")
    ast = p.ast()
    assert ast["type"] == "module" and not p.has_errors and p.issues() == []
    func = find(ast, "function_definition")[0]
    name = next(c for c in func["children"] if c.get("field") == "name")
    assert name == {"type": "identifier", "field": "name", "start": [4, 8], "end": [4, 11], "bytes": [28, 31], "text": "run"}
    assert PY[name["bytes"][0]:name["bytes"][1]] == b"run"
    assert not find(ast, ":")  # anonymous tokens dropped by default
    assert find(p.ast(named_only=False), ":")


def test_many_languages_and_detection(tmp_path):
    samples = {"a.ts": "const x: number = 1;", "b.tsx": "const c = <div/>;", "c.go": "package main\nfunc main() {}\n",
               "d.rs": "fn main() {}", "e.java": "class A {}", "f.js": "let a = 1;"}
    roots = {}
    for name, code in samples.items():
        (tmp_path / name).write_text(code, encoding="utf-8")
        p = parse_file(tmp_path / name)
        assert not p.has_errors, name
        roots[name] = (p.language, p.root.type)
    assert roots["a.ts"] == ("typescript", "program") and roots["b.tsx"] == ("tsx", "program")
    assert roots["c.go"][1] == "source_file" and roots["e.java"][1] == "program"
    assert detect_language("x.unknownext") is None
    assert detect_language("notes/requirements.txt") is None and detect_language("plugin/doc/help.txt") == "vimdoc"


def test_syntax_errors_are_reported():
    p = parse_source("x = 1\nclass :\n", "python")
    assert p.has_errors
    assert [(i.kind, i.start) for i in p.issues()] == [("error", (2, 0))]
    assert find(p.ast(), "ERROR")[0]["error"] is True  # error nodes survive named_only
    # recovery by inserting a token: reported as "missing", and kept in the AST although anonymous
    m = parse_source("def f(:\n    return 1\n", "python")
    assert [(i.kind, i.node_type) for i in m.issues()] == [("missing", ")")]
    assert find(m.ast(), ")")[0]["missing"] is True


def test_max_depth_and_deep_trees():
    ast = parse_source(PY, "python").ast(max_depth=1)
    assert all(c.get("truncated") or "text" in c for c in ast["children"])
    deep = "x = " + "(" * 3000 + "1" + ")" * 3000 + "\n"  # far beyond Python's recursion limit
    d = node_to_dict(parse_source(deep, "python").root)
    assert d["type"] == "module"


def test_errors(tmp_path):
    with pytest.raises(ParseError):
        parse_source("x", "no-such-language")
    (tmp_path / "notes.unknownext").write_text("hi")
    with pytest.raises(ParseError):
        parse_file(tmp_path / "notes.unknownext")
    with pytest.raises(ParseError):
        parse_file(tmp_path / "missing.py")


def test_cli(tmp_path, capsys):
    (tmp_path / "m.py").write_bytes(PY)
    assert main([str(tmp_path / "m.py"), "--max-depth", "2"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["language"] == "python" and out["ast"]["type"] == "module" and out["issues"] == []
    assert main([str(tmp_path / "missing.py")]) == 1
