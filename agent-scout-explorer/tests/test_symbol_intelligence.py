import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from symbol_intelligence import LspClient, ScipIndex, SymbolError, _enclosing, _short_name  # noqa: E402

UTIL_TS = "/** Upper-case s. */\nexport function helper(s: string): string {\n  return s.toUpperCase();\n}\n"
APP_TS = ('import { helper } from "./util";\n\nexport class Greeter {\n  greet(name: string): string {\n'
          '    return helper(name);\n  }\n}\n\nconst g = new Greeter();\nconsole.log(g.greet("x"), helper("y"));\n')
UTIL_PY = 'def helper(s: str) -> str:\n    """Upper-case s."""\n    return s.upper()\n'
APP_PY = ("from pkg.util import helper\n\n\nclass Greeter:\n    def greet(self, name: str) -> str:\n"
          "        return helper(name)\n\n\ndef main():\n    print(Greeter().greet('x'), helper('y'))\n")


def write(root: Path, files: dict) -> Path:
    for p, text in files.items():
        (root / p).parent.mkdir(parents=True, exist_ok=True)
        (root / p).write_text(text, encoding="utf-8", newline="\n")
    return root


@pytest.fixture(scope="module")
def ts_project(tmp_path_factory):
    return write(tmp_path_factory.mktemp("ts"), {
        "tsconfig.json": '{"compilerOptions":{"target":"es2020","module":"commonjs","strict":true},"include":["src"]}',
        "package.json": '{"name":"demo","version":"1.0.0"}', "src/util.ts": UTIL_TS, "src/app.ts": APP_TS})


@pytest.fixture(scope="module")
def py_project(tmp_path_factory):
    return write(tmp_path_factory.mktemp("py"), {"pkg/__init__.py": "", "pkg/util.py": UTIL_PY, "pkg/app.py": APP_PY})


def test_symbol_id_helpers():
    base = "scip-typescript npm demo 1.0.0 src/`app.ts`/"
    assert _short_name(base + "Greeter#greet().") == "greet"
    assert _short_name(base + "Greeter#greet().(name)") == "name"
    assert _enclosing(base + "Greeter#greet().(name)") == base + "Greeter#greet()."
    assert _enclosing(base + "Greeter#") is None  # file-level symbols have no container


@pytest.mark.skipif(not shutil.which("scip-typescript"), reason="scip-typescript not installed")
def test_scip_typescript(ts_project, tmp_path):
    ix = ScipIndex.build(ts_project, "typescript", output=tmp_path / "index.scip")
    assert (tmp_path / "index.scip").is_file()
    helper_def = [("src/util.ts", 2, 17)]
    assert [(l.path, l.line, l.column) for l in ix.definition("src/app.ts", 5, 12)] == helper_def  # call site
    assert [(l.path, l.line, l.column) for l in ix.definition("src/app.ts", 5, 14)] == helper_def  # mid-identifier
    refs = ix.references("src/util.ts", 2, 17)
    assert [(l.path, l.line) for l in refs] == [("src/app.ts", 1), ("src/app.ts", 5), ("src/app.ts", 10), ("src/util.ts", 2)]
    assert len(ix.references("src/util.ts", 2, 17, include_declaration=False)) == 3
    syms = {s.name: s for s in ix.document_symbols("src/app.ts")}
    assert (syms["Greeter"].kind, syms["greet"].kind, syms["greet"].container) == ("Class", "Method", "Greeter")
    assert syms["name"].container == "greet"
    helper = ix.workspace_symbols("HELP")
    assert [(s.name, s.kind) for s in helper] == [("helper", "Function")]
    assert "function helper(s: string): string" in helper[0].documentation and "Upper-case s." in helper[0].documentation
    assert ix.definition("src/app.ts", 2, 1) == [] and ix.definition("nope.ts", 1, 1) == []


@pytest.mark.skipif(not shutil.which("scip-python"), reason="scip-python not installed")
def test_scip_python(py_project):
    # py_project is not a git repo (no HEAD): the case that crashed scip-python; on Windows the RegExp shim is needed
    ix = ScipIndex.build(py_project, "python", timeout=600)
    helper_def = [("pkg/util.py", 1, 5)]
    assert [(l.path, l.line, l.column) for l in ix.definition("pkg/app.py", 6, 16)] == helper_def
    assert [(l.path, l.line) for l in ix.references("pkg/util.py", 1, 5)] == [
        ("pkg/app.py", 1), ("pkg/app.py", 6), ("pkg/app.py", 10), ("pkg/util.py", 1)]
    syms = {s.name: (s.kind, s.container) for s in ix.document_symbols("pkg/app.py")}
    assert syms["Greeter"] == ("Type", None) and syms["greet"] == ("Method", "Greeter")
    assert syms["main"] == ("Function", None) and syms["name"] == ("Parameter", "greet")


@pytest.mark.parametrize("language,files,path,call,defn", [
    pytest.param("python", "py_project", "pkg/app.py", (6, 16), ("pkg/util.py", 1, 5),
                 marks=pytest.mark.skipif(not shutil.which("pyright-langserver"), reason="pyright not installed")),
    pytest.param("typescript", "ts_project", "src/app.ts", (5, 12), ("src/util.ts", 2, 17),
                 marks=pytest.mark.skipif(not shutil.which("typescript-language-server"), reason="tsserver not installed")),
])
def test_lsp(language, files, path, call, defn, request):
    root = request.getfixturevalue(files)
    with LspClient.for_language(language, root, timeout=60) as lsp:
        # first query right after start: must already see the whole project, not an import alias
        assert [(l.path, l.line, l.column) for l in lsp.definition(path, *call)] == [defn]
        refs = {(l.path, l.line) for l in lsp.references(path, *call)}
        assert {(path, 1), (path, call[0]), defn[:2]} <= refs
        syms = {s.name: s for s in lsp.document_symbols(path)}
        assert syms["Greeter"].kind == "Class" and syms["greet"].kind == "Method" and syms["greet"].container == "Greeter"
        assert "Upper-case s." in (lsp.hover(path, *call) or "")
        assert any(s.name == "helper" for s in lsp.workspace_symbols("helper"))
        builtin = lsp.definition(path, 10, 5) if language == "python" else lsp.definition(path, 10, 1)
        assert builtin and Path(builtin[0].path).is_absolute()  # outside root: absolute path


def test_errors(tmp_path):
    with pytest.raises(SymbolError):
        ScipIndex.build(tmp_path, "cobol")
    with pytest.raises(SymbolError):
        LspClient.for_language("cobol", tmp_path)
    with pytest.raises(SymbolError):
        LspClient(["no-such-language-server"], tmp_path)
    (tmp_path / "bad.scip").write_bytes(b"\x0f\xff")
    with pytest.raises((SymbolError, IndexError)):
        ScipIndex.load(tmp_path / "bad.scip")
