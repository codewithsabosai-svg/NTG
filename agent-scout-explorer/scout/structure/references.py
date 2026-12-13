"""Reference discovery: ripgrep finds candidate lines (Phase 2), Tree-sitter keeps only real code identifiers."""
from __future__ import annotations

import re
from collections import Counter

from ..repo_fs import BoundaryError
from ..retrieval import FileFilter, SearchRequest
from .extract import parse
from .grammars import grammar_for, load
from .schemas import Reference, ReferenceResult

IDENT = re.compile(r"^[A-Za-z_$][\w$]*$")
STRING_TYPES = {"string", "string_content", "string_fragment", "template_string", "interpreted_string_literal",
                "raw_string_literal", "string_literal", "char_literal", "character_literal", "text_block",
                "escape_sequence"}
CODE_IN_STRING = {"template_substitution", "interpolation", "format_expression"}  # `${x}` / f"{x}" are code
IMPORT_TYPES = {"import_statement", "import_from_statement", "import_declaration", "import_spec",
                "use_declaration", "import_clause"}
CALL_TYPES = {"call": "function", "call_expression": "function", "new_expression": "constructor",
              "method_invocation": "name", "object_creation_expression": "type"}
MEMBER_TYPES = {"attribute", "member_expression", "selector_expression", "field_expression", "scoped_identifier",
                "field_access"}


def comment_or_string(node) -> str | None:
    p = node
    while p is not None:
        if "comment" in p.type:
            return "comment"
        if p.type in CODE_IN_STRING:
            return None
        if p.type in STRING_TYPES:
            return "string"
        p = p.parent
    return None


def classify(node, def_starts: set[int]) -> str:
    """comment | string | definition | import | call | type | attribute | identifier."""
    cs = comment_or_string(node)
    if cs:
        return cs
    if node.start_byte in def_starts:
        return "definition"
    a = node.parent
    while a is not None:
        if a.type in IMPORT_TYPES:
            return "import"
        if a.type in CALL_TYPES or a.type.endswith("_statement") or a.type.endswith("_declaration") \
                or a.type in ("block", "module", "program", "source_file"):
            break
        a = a.parent
    # climb member chains while we are their right-hand (property/field/attribute) side
    cur, par = node, node.parent
    while par is not None and par.type in MEMBER_TYPES and cur.start_byte != par.start_byte:
        cur, par = par, par.parent
    if par is not None and par.type in CALL_TYPES:
        callee = par.child_by_field_name(CALL_TYPES[par.type])
        if callee is not None and callee.start_byte == cur.start_byte and callee.end_byte == cur.end_byte:
            return "call"
    if "type" in node.type:
        return "type"
    if node.parent is not None and node.parent.type in MEMBER_TYPES and node.start_byte != node.parent.start_byte:
        return "attribute"
    return "identifier"


def find_references(index, retrieval, name: str | None = None, symbol_id: str | None = None,
                    include_definitions: bool = True, budget=None) -> ReferenceResult:
    sym = index.symbol(symbol_id) if symbol_id else None
    if symbol_id and sym is None:
        raise KeyError(f"unknown symbol {symbol_id}")
    name = sym.name if sym else name
    if not name or not IDENT.match(name):
        raise ValueError(f"not an identifier: {name!r}")
    word = re.fullmatch(r"\w+", name) is not None
    req = SearchRequest([rf"\b{name}\b" if word else name], mode="regex" if word else "literal",
                        filters=FileFilter(), max_returned_matches=index.limits.max_references)
    res = retrieval.search(req, budget)
    by_file = index.languages.by_file if index.languages else {}
    aliases = index.languages.aliases if index.languages else {}
    excluded: Counter[str] = Counter()
    refs: list[Reference] = []
    trees: dict[str, tuple] = {}
    nb = name.encode()

    for m in res.matches:
        lang, kind = by_file.get(m.path, (None, None))
        g = grammar_for(lang, aliases.get(lang, ())) if kind == "programming" else None
        loaded = load(g.key) if g else None
        conf_base = index.link_confidence(m.path, sym.path) if sym else "name_only"
        if loaded is None:  # docs/config/data, or a language without a grammar: unverified textual hit
            refs.append(Reference(m.path, m.line, m.submatches[0].start if m.submatches else 0, "identifier",
                                  "textual", m.preview[:160], m.match_id, None))
            continue
        if m.path not in trees:
            try:
                with index.fs.open_validated(m.path, m.file_version) as (fh, rv):
                    data = fh.read(index.limits.max_file_bytes + 1)
                stale = rv.changed  # changed between the search and this read: offsets may be wrong
                tree = None if stale or len(data) > index.limits.max_file_bytes else parse(data, loaded, index.limits)
                defs = {s.name_location.start_byte for s in index.outline(m.path)} \
                    if not stale and index.files.get(m.path) and index.files[m.path].sha256 == _sha(data) else None
                trees[m.path] = (tree, data, stale, defs)
            except (BoundaryError, OSError):
                trees[m.path] = (None, b"", True, None)
        tree, data, stale, defs = trees[m.path]
        if stale:
            excluded["stale"] += 1
            continue
        if tree is None:
            excluded["unparsed"] += 1
            continue
        for sub in m.submatches:
            b0 = m.byte_offset + sub.start
            if data[b0:b0 + len(nb)] != nb:  # byte-level check that the offset still points at the name
                excluded["stale"] += 1
                continue
            node = tree.root_node.descendant_for_byte_range(b0, b0 + len(nb))
            cs = comment_or_string(node) if node is not None else None
            if cs:  # the name inside a docstring/comment: the smallest node is the whole literal
                excluded[cs] += 1
                continue
            if node is None or node.text != nb:
                excluded["other_identifier"] += 1
                continue
            kind = classify(node, defs or set())
            if kind in ("comment", "string"):
                excluded[kind] += 1
                continue
            if sym and kind == "definition" and b0 == sym.name_location.start_byte and m.path == sym.path:
                excluded["self_definition"] += 1
                continue
            if kind == "definition" and not include_definitions:
                excluded["definition"] += 1
                continue
            refs.append(Reference(m.path, m.line, sub.start, kind, conf_base, m.preview[:160], m.match_id, node.type))

    return ReferenceResult(name, symbol_id, refs, dict(sorted(excluded.items())), res.status,
                           {"eligible": res.coverage.eligible_files, "searched": res.coverage.searched_files,
                            "truncation": res.coverage.truncation_reasons},
                           truncated=res.status == "incomplete")


def _sha(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()
