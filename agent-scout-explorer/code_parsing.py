"""Parse source code with tree-sitter and extract its AST.

Grammars come from tree-sitter-language-pack (300+ languages). Note: on a machine where the pack has
never run, the first get_language downloads its grammar bundle; after that it works offline from cache.

AST nodes are plain dicts, ready for JSON:
  {"type", "field"?, "start": [line, column], "end": [line, column], "bytes": [start, end],
   "children"? | "text"?, "error"? | "missing"?, "truncated"?}
Lines are 1-based (as in code_search); columns are 0-based byte offsets, as tree-sitter reports them.
Usage: python code_parsing.py FILE [--language NAME] [--max-depth N] [--all-nodes]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import tree_sitter as ts
import tree_sitter_language_pack as pack

MAX_FILE_BYTES = 2_000_000  # beyond this, files are almost always generated or minified
MAX_TEXT = 200              # leaf text kept per node


class ParseError(RuntimeError):
    """File cannot be parsed: unknown language, too large, unreadable."""


@dataclass(frozen=True)
class ParseIssue:
    kind: str           # "error" (unparseable span) or "missing" (parser inserted an expected token)
    node_type: str
    start: tuple[int, int]
    end: tuple[int, int]


@dataclass
class ParsedFile:
    language: str
    tree: ts.Tree
    path: str | None = None

    @property
    def root(self) -> ts.Node:
        return self.tree.root_node

    @property
    def has_errors(self) -> bool:
        # Not proof of invalid code: grammars lag languages (e.g. TS `using` as a name, `f<typeof import(...)>()`).
        # tree-sitter recovers locally, so the rest of the tree stays usable.
        return self.root.has_error

    def issues(self) -> list[ParseIssue]:
        """Every ERROR and MISSING node, in source order. Only subtrees flagged has_error are visited."""
        out, stack = [], [self.root] if self.root.has_error else []
        while stack:
            n = stack.pop()
            if n.is_error or n.is_missing:
                out.append(ParseIssue("error" if n.is_error else "missing", n.type, _pos(n.start_point), _pos(n.end_point)))
            stack.extend(c for c in reversed(n.children) if c.has_error or c.is_missing)
        return out

    def ast(self, *, named_only: bool = True, max_depth: int | None = None) -> dict:
        return node_to_dict(self.root, named_only=named_only, max_depth=max_depth)


def _pos(point) -> tuple[int, int]:
    return point.row + 1, point.column


@lru_cache(maxsize=None)
def _parser(language: str) -> ts.Parser:
    try:
        return ts.Parser(pack.get_language(language))
    except Exception as e:  # the pack raises DownloadError/LanguageNotFoundError for unknown names
        raise ParseError(f"no tree-sitter grammar for {language!r}: {e}") from e


def detect_language(path: str | Path) -> str | None:
    """tree-sitter grammar name from the file name/extension (e.g. "python", "tsx"), or None."""
    lang = pack.detect_language_from_path(str(path))
    # The pack maps every .txt to vimdoc; plain text has no grammar. Vim help lives in doc/ folders.
    if lang == "vimdoc" and Path(path).suffix == ".txt" and Path(path).parent.name != "doc":
        return None
    return lang


def parse_source(source: bytes | str, language: str) -> ParsedFile:
    if isinstance(source, str):
        source = source.encode("utf-8")
    return ParsedFile(language, _parser(language).parse(source))


def parse_file(path: str | Path, language: str | None = None) -> ParsedFile:
    path = Path(path)
    language = language or detect_language(path)
    if not language:
        raise ParseError(f"cannot tell the language of {path}: pass language=")
    try:
        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ParseError(f"{path} is {size:,} bytes, over MAX_FILE_BYTES ({MAX_FILE_BYTES:,})")
        source = path.read_bytes()
    except OSError as e:
        raise ParseError(f"cannot read {path}: {e}") from e
    parsed = parse_source(source, language)
    parsed.path = path.as_posix()
    return parsed


def node_to_dict(node: ts.Node, *, named_only: bool = True, max_depth: int | None = None) -> dict:
    """Convert a node and its subtree to nested dicts. Iterative: deep trees cannot hit the recursion limit.

    named_only drops anonymous tokens (punctuation, keywords) but keeps ERROR and MISSING nodes.
    max_depth=N keeps N levels below node; cut nodes get "truncated": True.
    """
    def make(n: ts.Node, field: str | None) -> dict:
        d = {"type": n.type}
        if field:
            d["field"] = field
        d |= {"start": list(_pos(n.start_point)), "end": list(_pos(n.end_point)), "bytes": [n.start_byte, n.end_byte]}
        if n.is_error:
            d["error"] = True
        if n.is_missing:
            d["missing"] = True
        return d

    root = make(node, None)
    stack = [(node, root, 0)]
    while stack:
        n, d, depth = stack.pop()
        kids = [(c, n.field_name_for_child(i)) for i, c in enumerate(n.children)
                if not named_only or c.is_named or c.is_missing]
        if not kids:
            d["text"] = (n.text or b"").decode("utf-8", "replace")[:MAX_TEXT]
            continue
        if max_depth is not None and depth >= max_depth:
            d["truncated"] = True
            continue
        d["children"] = [make(c, f) for c, f in kids]
        stack.extend((c, cd, depth + 1) for (c, _), cd in zip(kids, d["children"]))
    return root


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Parse a source file with tree-sitter and print its AST as JSON.")
    ap.add_argument("file")
    ap.add_argument("--language", help="tree-sitter grammar name; default: from the file extension")
    ap.add_argument("--max-depth", type=int)
    ap.add_argument("--all-nodes", action="store_true", help="include anonymous tokens (punctuation, keywords)")
    a = ap.parse_args(argv)
    try:
        parsed = parse_file(a.file, a.language)
    except ParseError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"path": parsed.path, "language": parsed.language, "has_errors": parsed.has_errors,
                      "issues": [vars(i) for i in parsed.issues()],
                      "ast": parsed.ast(named_only=not a.all_nodes, max_depth=a.max_depth)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
