"""Tree-sitter extraction: definitions, imports and calls with exact source locations. Pure: bytes in, data out.

One path for every grammar: captures come from the grammar's synthesized query plus its tags.scm
(grammars.py); their meaning comes from the shared naming conventions (conventions.py).
"""
from __future__ import annotations

import bisect
import hashlib
import warnings
from functools import lru_cache

import tree_sitter as ts

from .conventions import (BINDING_FIELDS, CONTAINER_KINDS, MODULE_FIELDS, PRIORITY, PRIVATE_WORDS, PUBLIC_WORDS,
                          callee, final_name, is_function_value, identifier_like, in_expression_or_type, is_import_kind, is_string,
                          string_value, symbol_kind, text, words)
from .grammars import Loaded
from .schemas import Call, FileStructure, Import, Location, StructureLimits, Symbol


def loc(n: ts.Node) -> Location:
    return Location(n.start_point[0] + 1, n.start_point[1], n.end_point[0] + 1, n.end_point[1],
                    n.start_byte, n.end_byte)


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


def _span(n: ts.Node) -> tuple[int, int]:
    return n.start_byte, n.end_byte


def _inside(n: ts.Node, outer: ts.Node) -> bool:
    return outer.start_byte <= n.start_byte and n.end_byte <= outer.end_byte and _span(n) != _span(outer)


# ---------- imports ----------
def _module_node(n: ts.Node) -> ts.Node | None:
    for f in MODULE_FIELDS:
        c = n.child_by_field_name(f)
        if c is not None:
            return c
    return None


def _anchor(mod: ts.Node) -> str:
    """A leading keyword segment (`crate::`, `self::`, `super::`): a named node whose kind is its own text."""
    leaf = mod
    while leaf.child_count:
        leaf = leaf.children[0]
    return text(leaf) if leaf.is_named and leaf.type == text(leaf) and not identifier_like(leaf) else ""


def _names_aliases(n: ts.Node, skip: ts.Node, mod_start: int) -> tuple[list[str], list[str]]:
    names: list[str] = []
    aliases: list[str] = []
    lead = n.child_by_field_name("name")
    if lead is not None and lead.end_byte <= mod_start:      # `alias "module"` (name before the module)
        aliases.append(text(lead))
    else:
        lead = None
    stack = [c for c in reversed(n.named_children) if _span(c) != _span(skip)]
    while stack:
        c = stack.pop()
        if lead is not None and _span(c) == _span(lead):
            continue
        alias = c.child_by_field_name("alias")
        if alias is not None:
            nm = c.child_by_field_name("name")
            if nm is not None:
                names.append(text(nm))
            aliases.append(text(alias))
        elif "namespace" in words(c.type):                    # `* as ns`
            ids = [k for k in c.named_children if identifier_like(k)]
            aliases.extend(text(k) for k in ids[-1:])
        elif identifier_like(c):
            names.append(text(c))
        else:
            stack.extend(reversed(c.named_children))
    return list(dict.fromkeys(names)), list(dict.fromkeys(aliases))


def _imports_of(n: ts.Node) -> list[tuple[str, list[str], list[str], str]]:
    """(module, names, aliases, anchor) for one import statement."""
    mod = _module_node(n)
    if mod is not None:
        names, aliases = _names_aliases(n, mod, mod.start_byte)
        while True:
            alias, inner = mod.child_by_field_name("alias"), _module_node(mod)
            if alias is not None and inner is not None:           # `use a::b as c`
                aliases, mod = aliases + [text(alias)], inner
            elif inner is not None and any("list" in words(c.type) for c in mod.named_children):
                more, more_aliases = _names_aliases(mod, inner, inner.start_byte)   # `use std::{fmt, io}`
                names, aliases, mod = names + more, aliases + more_aliases, inner
            else:
                break
        return [(string_value(mod), names, aliases, _anchor(mod))]
    out = []
    for m in n.children_by_field_name("name"):                # `import a.b as c, d`: each name is a module
        if m.child_by_field_name("alias") is not None:
            inner = m.child_by_field_name("name")
            out.append((text(inner), [], [text(m.child_by_field_name("alias"))], _anchor(inner)))
        else:
            out.append((string_value(m), [], [], _anchor(m)))
    if out:
        return out
    first = next((c for c in n.named_children if identifier_like(c) or is_string(c) or c.named_child_count), None)
    return [(string_value(first), [], [], _anchor(first))] if first is not None else []


def _statements(nodes: list[ts.Node]) -> list[ts.Node]:
    """Outermost import nodes, split into their specs when the specs carry the module (import (...) lists)."""
    nodes = sorted({_span(n): n for n in nodes if not in_expression_or_type(n)}.values(), key=lambda n: n.start_byte)
    outer = [n for n in nodes if not any(_inside(n, o) for o in nodes)]
    out = []
    for o in outer:
        specs = [n for n in nodes if _inside(n, o) and _module_node(n) is not None]
        specs = [s for s in specs if not any(_inside(s, t) for t in specs)]
        out.extend(specs if specs and _module_node(o) is None else [o])
    return out


# ---------- exports ----------
def _exported(node: ts.Node, name: str, loaded: Loaded) -> bool | None:
    """From syntax only: export statements, visibility modifiers, the leading-underscore convention."""
    if loaded.has_export_syntax:
        p = node.parent
        while p is not None:
            if "export" in words(p.type):
                return True
            p = p.parent
    found: set[str] = set()
    for c in node.children[:6]:                               # modifiers precede the name
        w = words(c.type)
        if c.type in PUBLIC_WORDS | PRIVATE_WORDS:
            found.add(c.type)
        elif w & {"modifier", "modifiers", "visibility"}:
            found.update(text(c).lower().replace("(", " ").split())
    if found & PRIVATE_WORDS or (name.startswith("_") and not name.startswith("__")):
        return False
    if found & PUBLIC_WORDS:
        return True
    return False if loaded.has_export_syntax else None


def _receiver_name(r: ts.Node) -> str:
    """Type a receiver/scope refers to: `(s *Srv)` -> Srv, `impl<T> Foo<T>` -> Foo."""
    best = None
    stack = [r]
    while stack:
        c = stack.pop()
        if c.type.endswith("type_identifier"):
            return text(c)
        if identifier_like(c) and best is None:
            best = c
        stack.extend(reversed(c.named_children))
    return text(best) if best is not None else text(r).split("<", 1)[0].strip()


def _refine(kind: str, node: ts.Node) -> str:
    """`type S struct{...}` is a struct: a type definition takes the kind its body declares."""
    if kind != "type":
        return kind
    for f in ("type", "value", "body"):
        c = node.child_by_field_name(f)
        k = symbol_kind(c.type) if c is not None else None
        if k in CONTAINER_KINDS:
            return k
    return kind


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
    if not loaded.queries:
        fs.detail = "the grammar yields no usable query"

    defs: dict[tuple[int, int], tuple[str, ts.Node, ts.Node, ts.Node | None]] = {}   # name span -> def
    scopes: list[tuple[ts.Node, ts.Node]] = []
    import_nodes: list[ts.Node] = []
    callees: dict[int, ts.Node] = {}                                                # name start -> name node
    import_calls: list[ts.Node] = []
    for qi, query in enumerate(loaded.queries):
        cursor = ts.QueryCursor(query)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            cursor.timeout_micros = limits.parse_timeout_ms * 1000
        for _, caps in cursor.matches(root):
            dkey = next((k for k in caps if k.startswith("definition.")), None)
            node = name = recv = None
            if dkey:
                node = caps[dkey][0]
                name = (caps.get("name") or [node.child_by_field_name("name")])[0]
                recv = (caps.get("receiver") or [node.child_by_field_name("receiver")])[0]
                kind = _refine(dkey.split(".", 1)[1], node)
            elif "binding" in caps:                            # const f = () => ..., f = lambda: ...
                node = caps["binding"][0]
                for name_f, value_f in BINDING_FIELDS:
                    cand, value = node.child_by_field_name(name_f), node.child_by_field_name(value_f)
                    if cand is not None and identifier_like(cand) and is_function_value(value):
                        name, kind = cand, "function"
                        break
            if name is not None:
                if "\n" in text(name) or len(text(name)) > 200:
                    continue
                prev = defs.get(_span(name))
                # synthesized patterns (qi == 0) win; tags.scm only fills names they missed
                if prev is None or (qi == 0 and (recv is not None and prev[3] is None
                                                 or PRIORITY.get(kind, 1) > PRIORITY.get(prev[0], 1))):
                    defs[_span(name)] = (kind, node, name, recv)
            if "scope" in caps:
                scope = caps["scope"][0]
                if scope.child_by_field_name("type") is not None:
                    scopes.append((scope, scope.child_by_field_name("type")))
            if "import" in caps:
                import_nodes.append(caps["import"][0])
            if "call" in caps or "reference.call" in caps:
                target = final_name(callee(caps["call"][0])) if "call" in caps else (caps.get("name") or [None])[0]
                if target is not None:
                    callees.setdefault(target.start_byte, target)
                    if is_import_kind(text(target).lower()):       # require("x"), import("x"), require_relative
                        import_calls.append((caps.get("call") or caps["reference.call"])[0])
        if cursor.did_exceed_match_limit:
            fs.truncated.append("query_match_limit")

    # ---------- imports ----------
    imports: dict[tuple[int, str], dict] = {}
    for stmt in _statements(import_nodes):
        for mod, names, aliases, anchor in _imports_of(stmt):
            if mod:
                e = imports.setdefault((stmt.start_byte, mod), {"stmt": stmt, "names": [], "aliases": [], "anchor": anchor})
                e["names"] += [x for x in names if x not in e["names"]]
                e["aliases"] += [x for x in aliases if x not in e["aliases"]]
    for call in import_calls:                                   # require("x"), import("x"), require_relative "x"
        arg = next((c for c in call.named_children if is_string(c)), None)
        args = call.child_by_field_name("arguments")
        if arg is None and args is not None:
            arg = next((c for c in args.named_children if is_string(c)), None)
        if arg is not None and string_value(arg):
            imports.setdefault((call.start_byte, string_value(arg)), {"stmt": call, "names": [], "aliases": [], "anchor": ""})
    for (_, mod), e in sorted(imports.items()):
        if len(fs.imports) >= limits.max_imports_per_file:
            fs.truncated.append("imports")
            break
        fs.imports.append(Import(path, mod, e["names"], e["aliases"], e["stmt"].start_point[0] + 1, loc(e["stmt"]),
                                 e["anchor"]))

    # ---------- definitions: nesting, receivers, scopes ----------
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
        name = text(name_node)
        parent = fs.symbols[parents[i]] if parents[i] is not None else None
        scope = max((s for s in scopes if _inside(node, s[0]) and (parent is None or s[0].start_byte > parent.location.start_byte)),
                    key=lambda s: s[0].start_byte, default=None)
        if kind == "function" and (scope or (parent and parent.kind in CONTAINER_KINDS)):
            kind = "method"
        if scope is not None:
            qualified = f"{_receiver_name(scope[1])}.{name}"
        elif parent:
            qualified = f"{parent.qualified_name}.{name}"
        elif receiver is not None:
            qualified = f"{_receiver_name(receiver)}.{name}"
        else:
            qualified = name
        n = seen.get((qualified, kind), 0)
        seen[(qualified, kind)] = n + 1
        sid = "s" + hashlib.sha1(f"{path}\0{qualified}\0{kind}\0{n}".encode()).hexdigest()[:12]
        first = text(node).split("\n", 1)[0].strip()
        fs.symbols.append(Symbol(sid, name, qualified, kind, path, key, loc(node), loc(name_node),
                                 parent.symbol_id if parent else None, _exported(node, name, loaded),
                                 first[:limits.max_signature_chars]))

    # ---------- calls, attributed to the innermost enclosing definition ----------
    starts = [s.location.start_byte for s in fs.symbols]
    for c in sorted(callees.values(), key=lambda n: n.start_byte):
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
        fs.calls.append(Call(path, text(c), caller, c.start_point[0] + 1, c.start_point[1]))
    return fs
