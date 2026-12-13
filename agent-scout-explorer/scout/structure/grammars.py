"""Dynamic Tree-sitter grammar registry and query synthesis. No language is named anywhere.

Grammars are discovered: installed `tree-sitter-<x>` packages (any distribution exposing language*() functions),
then tree-sitter-language-pack. A detected language (Phase 1 name + aliases) matches a grammar by alias.

Each grammar's query is generated from the grammar itself: its named node kinds are filtered by the naming
conventions in conventions.py into bare-kind patterns; fields are read from matched nodes in extract.py.
The grammar's own tags.scm, when shipped, is merged in as a second query for anything the conventions miss.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import tree_sitter as ts

from .conventions import (BINDING_WORDS, NOT_SYMBOL_WORDS, SCOPE_WORDS, is_call_kind, is_definition_kind,
                          is_import_kind, symbol_kind, words)

QUERY_VERSION = "synth-2"   # bump when synthesis rules change: cached extractions are re-parsed


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9+#]", "", s.lower())


@dataclass(frozen=True)
class Source:
    key: str                 # grammar id, e.g. "python", "c_sharp", "tsx"
    origin: str              # "package:<dist>" | "language-pack"
    module: str
    func: str | None         # language function for packages
    version: str


@lru_cache(maxsize=1)
def discover() -> dict[str, list[Source]]:
    """norm(key) -> sources, best first, without loading any grammar: per-language package, then the pack."""
    found: dict[str, list[Source]] = {}
    try:
        import tree_sitter_language_pack as pack
        ver = importlib.metadata.version("tree-sitter-language-pack")
        for name in pack.manifest_languages():
            found.setdefault(norm(name), []).append(Source(name, "language-pack", "tree_sitter_language_pack", None, ver))
    except (ImportError, importlib.metadata.PackageNotFoundError, AttributeError):
        pass
    for dist in importlib.metadata.distributions():
        dname = (dist.metadata.get("Name") or "").lower()
        if not dname.startswith("tree-sitter-") or dname == "tree-sitter-language-pack":
            continue
        mod = dname.replace("-", "_")
        try:
            m = importlib.import_module(mod)
        except ImportError:
            continue
        base = dname.removeprefix("tree-sitter-").replace("-", "_")
        for fn in sorted(a for a in dir(m) if a == "language" or a.startswith("language_")):
            key = base if fn == "language" else fn.removeprefix("language_")
            found.setdefault(norm(key), []).insert(0, Source(key, f"package:{dname}", mod, fn, dist.version))
    return found


def grammar_for(language: str | None, aliases: list[str] | tuple[str, ...] = ()) -> Source | None:
    """Match a detected language to a discovered grammar via its normalized name and aliases."""
    if not language:
        return None
    reg = discover()
    for a in (norm(language), *(norm(x) for x in aliases)):
        if a in reg:
            return reg[a][0]
    return None


@dataclass
class Loaded:
    source: Source
    language: ts.Language
    queries: list[ts.Query]  # synthesized first, then the grammar's tags.scm
    query_sources: list[str]
    has_export_syntax: bool  # the grammar has export nodes: definitions outside them are not exported
    fingerprint: str         # grammar version + query hash: cache entries from another extractor are re-parsed


def synthesize(lang: ts.Language) -> str:
    """One bare-kind pattern per node kind whose name marks it as a definition, binding, scope, call or import.
    Fields (name, receiver, value, callee, ...) are read in Python: field patterns are not compiled because
    the query compiler's impossible-pattern check can crash on some grammars."""
    out: list[str] = []
    for i in range(lang.node_kind_count):
        if not lang.node_kind_is_named(i) or not lang.node_kind_is_visible(i):
            continue
        k = lang.node_kind_for_id(i)
        w = words(k)
        if is_definition_kind(k):
            out.append(f"({k}) @definition.{symbol_kind(k)}")
        elif w & BINDING_WORDS and not w & NOT_SYMBOL_WORDS:
            out.append(f"({k}) @binding")
        if w & SCOPE_WORDS:
            out.append(f"({k}) @scope")
        if is_call_kind(k):
            out.append(f"({k}) @call")
        if is_import_kind(k):
            out.append(f"({k}) @import")
    patterns = list(dict.fromkeys(out))
    try:
        ts.Query(lang, "\n".join(patterns))
    except Exception:  # keep the patterns this grammar accepts (bare kinds compile safely one by one)
        patterns = [p for p in patterns if _compiles(lang, p)]
    return "\n".join(patterns)


def _compiles(lang: ts.Language, pattern: str) -> bool:
    try:
        ts.Query(lang, pattern)
        return True
    except Exception:
        return False


def _tags_query(src: Source) -> str | None:
    if src.origin == "language-pack":
        import tree_sitter_language_pack as pack
        try:
            return pack.get_tags_query(src.key) or None
        except Exception:
            return None
    spec = importlib.util.find_spec(src.module)
    if spec and spec.origin:
        for p in sorted(Path(spec.origin).parent.rglob("tags.scm")):
            return p.read_text("utf-8", errors="replace")
    return None


def _language(src: Source) -> ts.Language | None:
    try:
        if src.origin == "language-pack":
            import tree_sitter_language_pack as pack
            return pack.get_language(src.key)
        return ts.Language(getattr(importlib.import_module(src.module), src.func)())
    except Exception:
        return None


@lru_cache(maxsize=None)
def load(key: str) -> Loaded | None:
    """First loadable source for this grammar, with its synthesized + tags.scm queries. None if none loads."""
    for src in discover().get(norm(key), []):
        lang = _language(src)
        if lang is None:
            continue
        queries, sources, texts = [], [], []
        for name, q in (("synthesized", synthesize(lang)), ("tags.scm", _tags_query(src))):
            if not q:
                continue
            try:
                queries.append(ts.Query(lang, q))
            except Exception:  # e.g. a tags.scm using a predicate dialect py-tree-sitter rejects
                continue
            sources.append(name)
            texts.append(q)
        has_export = any("export" in words(lang.node_kind_for_id(i)) for i in range(lang.node_kind_count)
                         if lang.node_kind_is_named(i))
        digest = hashlib.sha1("\0".join(texts).encode()).hexdigest()[:10]
        return Loaded(src, lang, queries, sources, has_export, f"{src.origin}:{src.version}:{QUERY_VERSION}:{digest}")
    return None


def available() -> dict[str, int]:
    """Cheap capability summary (no grammar is loaded)."""
    out: dict[str, int] = {"grammars": len(discover())}
    for srcs in discover().values():
        for s in srcs:
            o = s.origin if s.origin == "language-pack" else "packages"
            out[o] = out.get(o, 0) + 1
    return out
