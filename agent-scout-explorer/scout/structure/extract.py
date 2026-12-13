"""Tree-sitter extraction: definitions, imports and calls with exact source locations. Pure: bytes in, data out."""
from __future__ import annotations

import bisect
import hashlib
import re
import warnings
from functools import lru_cache

import tree_sitter as ts

from .grammars import Loaded
from .schemas import Call, FileStructure, Import, Location, StructureLimits, Symbol

CONTAINERS = {"class", "interface", "struct", "trait", "enum", "object", "impl"}
_PRIORITY = {"method": 3, "class": 2, "interface": 2, "struct": 2, "enum": 2, "trait": 2, "module": 2,
             "function": 1, "type": 0}  # unknown tags.scm kinds (macro, constant, ...) rank 1

# Generic import extraction (languages without a curated overlay): syntax node types are matched by
# their words, not by a per-language list. "using_directive", "preproc_include", "import_header", ...
IMPORT_WORDS = {"import", "include", "using", "use", "require", "imports"}
IMPORT_CALLS = {"require", "require_relative", "require_once", "include", "include_once", "load", "import",
                "dofile", "source"}
_QUOTED = re.compile(r"""["'`<]([^"'`<>\n]{1,300})[>"'`]""")
_KEYWORD = re.compile(r"""\b(?:from|import|using|use|open|include|require|extern\s+crate|imports?)\b\s+
                          (?:static\s+|type\s+|func\s+|function\s+|const\s+)?([@\w.:/\\*-]+)""", re.X)
_EXPORT_WORDS = {"public", "export", "pub", "open"}
_PRIVATE_WORDS = {"private", "protected", "internal", "fileprivate", "priv"}


def loc(n: ts.Node) -> Location:
    return Location(n.start_point[0] + 1, n.start_point[1], n.end_point[0] + 1, n.end_point[1],
                    n.start_byte, n.end_byte)


def _text(n: ts.Node) -> str:
    return n.text.decode("utf-8", "replace") if n.text is not None else ""


@lru_cache(maxsize=None)
def _error_query(key: str, lang: ts.Language) -> ts.Query:
    return ts.Query(lang, "(ERROR) @e")


def parse(data: bytes, loaded: Loaded, limits: StructureLimits) -> ts.Tree | None:
    parser = ts.Parser(loaded.language)
    # progress_callback (the non-deprecated timeout API) segfaults in py-tree-sitter 0.25.2 on Windows;
    # timeout_micros still works and fails cleanly with ValueError.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        parser.timeout_micros = limits.parse_timeout_ms * 1000
    try:
        return parser.parse(data)
    except ValueError:
        return None


def generic_module(text: str) -> str | None:
    """Module named by an import statement's text: a quoted path, else the word after the keyword."""
    q = _QUOTED.search(text)
    if q:
        return q.group(1).strip()
    m = _KEYWORD.search(text)
    return m.group(1).rstrip(";,{").strip() if m else None


def _is_import_node(t: str) -> bool:
    return bool(IMPORT_WORDS & set(t.split("_")))


def _generic_imports(root: ts.Node, max_depth: int = 4) -> list[ts.Node]:
    """Outermost import-like nodes near the top of the tree; lists (import_list) are split into items."""
    out, stack = [], [(root, 0)]
    while stack:
        node, depth = stack.pop()
        for c in reversed(node.named_children):
            if _is_import_node(c.type):
                inner = [k for k in c.named_children if _is_import_node(k.type)]
                if inner and depth < max_depth:
                    stack.append((c, depth + 1))
                else:
                    out.append(c)
            elif depth < max_depth:
                stack.append((c, depth + 1))
    return sorted(out, key=lambda n: n.start_byte)


def _generic_exported(node: ts.Node) -> bool | None:
    p = node.parent
    while p is not None:
        if "export" in p.type:
            return True
        p = p.parent
    words: set[str] = set()
    for c in node.children[:6]:  # modifiers precede the name in every C-family/JVM/.NET/Swift grammar
        if c.type in _EXPORT_WORDS | _PRIVATE_WORDS:
            words.add(c.type)
        elif "modifier" in c.type or "visibility" in c.type:
            words.update(re.findall(r"[a-z]+", _text(c).lower()))
    if words & _PRIVATE_WORDS:
        return False
    return True if words & _EXPORT_WORDS else None


def _exported(key: str, node: ts.Node, name: str, qualified: str) -> bool | None:
    if key == "python":
        return not any(part.startswith("_") for part in qualified.split("."))
    if key == "go":
        return name[:1].isupper()
    if key == "rust":
        return any(c.type == "visibility_modifier" for c in node.children)
    if key == "java":
        return any(c.type == "modifiers" and b"public" in (c.text or b"") for c in node.children)
    if key in ("javascript", "typescript", "tsx"):
        p = node.parent
        while p is not None:
            if p.type == "export_statement":
                return True
            p = p.parent
        return False
    return _generic_exported(node)


def extract(path: str, data: bytes, loaded: Loaded, limits: StructureLimits) -> FileStructure:
    key = loaded.source.key
    fs = FileStructure(path, key, "ok", None, hashlib.sha256(data).hexdigest(), 0)
    tree = parse(data, loaded, limits)
    if tree is None:
        fs.status, fs.detail = "timeout", f"parse exceeded {limits.parse_timeout_ms} ms"
        return fs
    root = tree.root_node
    if root.has_error:
        errs = ts.QueryCursor(_error_query(key, loaded.language)).captures(root).get("e", [])
        fs.error_nodes = max(1, len(errs))  # has_error also covers MISSING nodes the query cannot capture
        fs.status = "partial"

    defs: dict[tuple[int, int], tuple[str, ts.Node, ts.Node, ts.Node | None]] = {}
    imports: dict[tuple[int, str], dict] = {}
    calls: list[ts.Node] = []
    import_calls: list[tuple[ts.Node, ts.Node]] = []   # (call node, name node) for require-style imports
    cursor = None
    if loaded.query is None:
        fs.detail = "no symbol query for this grammar (no curated overlay, no tags.scm)"
        matches = []
    else:
        cursor = ts.QueryCursor(loaded.query)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            cursor.timeout_micros = limits.parse_timeout_ms * 1000
        matches = cursor.matches(root)
    for _, caps in matches:
        dkey = next((k for k in caps if k.startswith("definition.")), None)
        if dkey and "name" in caps:
            node, kind = caps[dkey][0], dkey.split(".", 1)[1]
            name_node = caps["name"][0]
            span = (name_node.start_byte, name_node.end_byte)  # one symbol per name: tags.scm may match it twice
            if span not in defs or _PRIORITY.get(kind, 1) > _PRIORITY.get(defs[span][0], 1):
                defs[span] = (kind, node, name_node, (caps.get("receiver") or [None])[0])
        elif "import" in caps and "import.module" in caps:
            stmt, mod = caps["import"][0], _text(caps["import.module"][0]).strip("\"'`")
            entry = imports.setdefault((stmt.start_byte, mod), {"stmt": stmt, "names": [], "aliases": []})
            for n in caps.get("import.name", []):
                if _text(n) not in entry["names"]:
                    entry["names"].append(_text(n))
            for n in caps.get("import.alias", []):
                if _text(n) not in entry["aliases"]:
                    entry["aliases"].append(_text(n))
        elif "call.name" in caps:
            calls.append(caps["call.name"][0])
        elif "reference.call" in caps and "name" in caps:  # standard tags.scm convention
            calls.append(caps["name"][0])
            if not loaded.curated_imports and _text(caps["name"][0]) in IMPORT_CALLS:
                import_calls.append((caps["reference.call"][0], caps["name"][0]))
    if cursor is not None and cursor.did_exceed_match_limit:
        fs.truncated.append("query_match_limit")
    if not loaded.curated_imports:
        for n in _generic_imports(root):
            mod = generic_module(_text(n))
            if mod:
                imports.setdefault((n.start_byte, mod), {"stmt": n, "names": [], "aliases": []})
        for call, name in import_calls:
            mod = generic_module(_text(call)[len(_text(name)):])  # the quoted argument after the callee
            if mod:
                imports.setdefault((call.start_byte, mod), {"stmt": call, "names": [], "aliases": []})

    # Nesting: innermost enclosing definition is the parent.
    ordered = sorted(defs.values(), key=lambda d: (d[1].start_byte, -d[1].end_byte))
    if len(ordered) > limits.max_symbols_per_file:
        ordered, fs.truncated = ordered[:limits.max_symbols_per_file], fs.truncated + ["symbols"]
    stack: list[int] = []
    parents: list[int | None] = []
    for i, (_, node, _, _) in enumerate(ordered):
        while stack and ordered[stack[-1]][1].end_byte <= node.start_byte:
            stack.pop()
        parents.append(stack[-1] if stack else None)
        stack.append(i)

    seen: dict[tuple[str, str], int] = {}
    for i, (kind, node, name_node, receiver) in enumerate(ordered):
        name = _text(name_node)
        parent = fs.symbols[parents[i]] if parents[i] is not None else None
        if kind == "function" and parent and parent.kind in CONTAINERS:
            kind = "method"
        if parent:
            qualified = f"{parent.qualified_name}.{name}"
        elif receiver is not None:
            qualified = f"{_text(receiver)}.{name}"
        else:
            qualified = name
        n = seen.get((qualified, kind), 0)
        seen[(qualified, kind)] = n + 1
        sid = "s" + hashlib.sha1(f"{path}\0{qualified}\0{kind}\0{n}".encode()).hexdigest()[:12]
        first = _text(node).split("\n", 1)[0].strip()
        fs.symbols.append(Symbol(sid, name, qualified, kind, path, key, loc(node), loc(name_node),
                                 parent.symbol_id if parent else None, _exported(key, node, name, qualified),
                                 first[:limits.max_signature_chars]))

    for (_, mod), e in sorted(imports.items()):
        if len(fs.imports) >= limits.max_imports_per_file:
            fs.truncated.append("imports")
            break
        fs.imports.append(Import(path, mod, e["names"], e["aliases"], e["stmt"].start_point[0] + 1, loc(e["stmt"])))

    starts = [s.location.start_byte for s in fs.symbols]
    for c in sorted(calls, key=lambda n: n.start_byte):
        if len(fs.calls) >= limits.max_calls_per_file:
            fs.truncated.append("calls")
            break
        j = bisect.bisect_right(starts, c.start_byte) - 1
        caller = None
        while j is not None and j >= 0:  # walk up from the nearest preceding definition until one contains the call
            s = fs.symbols[j]
            if s.location.start_byte <= c.start_byte < s.location.end_byte:
                caller = s.symbol_id
                break
            j = parents[j]
        fs.calls.append(Call(path, _text(c), caller, c.start_point[0] + 1, c.start_point[1]))
    return fs
