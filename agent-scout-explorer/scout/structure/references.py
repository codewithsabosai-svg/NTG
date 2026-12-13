"""Reference discovery: ripgrep finds candidate lines (Phase 2), Tree-sitter keeps only real code identifiers."""
from __future__ import annotations

import re
from collections import Counter

from ..repo_fs import BoundaryError
from ..retrieval import FileFilter, SearchRequest
from .conventions import (CODE_IN_STRING_WORDS, MEMBER_FIELDS, callee, is_call_kind, is_import_kind, is_string,
                          words)
from .extract import parse
from .grammars import grammar_for, load
from .schemas import Reference, ReferenceResult

IDENT = re.compile(r"^[A-Za-z_$][\w$]*$")


def comment_or_string(node) -> str | None:
    p = node
    while p is not None:
        w = words(p.type)
        if "comment" in w:
            return "comment"
        if w & CODE_IN_STRING_WORDS:
            return None
        if is_string(p):
            return "string"
        p = p.parent
    return None


def _same(a, b) -> bool:
    return a is not None and b is not None and a.start_byte == b.start_byte and a.end_byte == b.end_byte


def _member_rhs(cur) -> bool:
    """`cur` is the property/attribute/field side of its parent (obj.cur), not the object."""
    p = cur.parent
    return p is not None and not is_call_kind(p.type) and any(_same(p.child_by_field_name(f), cur)
                                                            for f in MEMBER_FIELDS + ("name",))


def classify(node, def_starts: set[int]) -> str:
    """comment | string | definition | import | call | type | attribute | identifier."""
    cs = comment_or_string(node)
    if cs:
        return cs
    if node.start_byte in def_starts:
        return "definition"
    a = node.parent
    while a is not None:
        if is_import_kind(a.type):
            return "import"
        w = words(a.type)
        if is_call_kind(a.type) or w & {"statement", "declaration", "block"} or a.parent is None:
            break
        a = a.parent
    cur = node                     # climb member chains while we are their right-hand side
    while _member_rhs(cur):
        cur = cur.parent
    par = cur.parent
    if par is not None and is_call_kind(par.type) and _same(callee(par), cur):
        return "call"
    if "type" in node.type:
        return "type"
    if node.parent is not None and any(_same(node.parent.child_by_field_name(f), node) for f in MEMBER_FIELDS):
        return "attribute"
    return "identifier"


def find_references(index, retrieval, name: str | None = None, symbol_id: str | None = None,
                    include_definitions: bool = True, budget=None, filters: FileFilter | None = None) -> ReferenceResult:
    """`filters` bounds the candidate search (e.g. a mission scope); default: the whole inventory."""
    sym = index.symbol(symbol_id) if symbol_id else None
    if symbol_id and sym is None:
        raise KeyError(f"unknown symbol {symbol_id}")
    name = sym.name if sym else name
    if not name or not IDENT.match(name):
        raise ValueError(f"not an identifier: {name!r}")
    word = re.fullmatch(r"\w+", name) is not None
    req = SearchRequest([rf"\b{name}\b" if word else name], mode="regex" if word else "literal",
                        filters=filters or FileFilter(), max_returned_matches=index.limits.max_references)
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
