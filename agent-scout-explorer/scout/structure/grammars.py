"""Dynamic Tree-sitter grammar registry.

Grammars are discovered, never listed:
  1. installed per-language packages (any `tree-sitter-<x>` distribution exposing language*() functions)
  2. tree-sitter-language-pack (300+ bundled grammars, offline), when installed
A detected language (Phase 1 name + Pygments aliases) is matched to a grammar by normalized alias.

Symbol queries, best first:
  curated   hand-tuned overlay below (precise kinds, exports, imports) for a few languages
  tags.scm  the grammar's own standard tags query (@definition.* / @reference.call), shipped with the grammar
  none      the file is still parsed (errors, generic imports) but yields no symbols
Imports: curated overlay, else generic extraction (extract.py) from import-like syntax nodes and require-style calls.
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

# ---------- curated overlays (optional precision; not a list of supported languages) ----------
# Capture conventions: @definition.<kind> + @name (+ @receiver), @import + @import.module (+ .name/.alias), @call.name
PY = r"""
(class_definition name: (identifier) @name) @definition.class
(function_definition name: (identifier) @name) @definition.function
(import_statement name: (dotted_name) @import.module) @import
(import_statement name: (aliased_import name: (dotted_name) @import.module alias: (identifier) @import.alias)) @import
(import_from_statement module_name: (_) @import.module name: (dotted_name) @import.name) @import
(import_from_statement module_name: (_) @import.module name: (aliased_import name: (dotted_name) @import.name alias: (identifier) @import.alias)) @import
(import_from_statement module_name: (_) @import.module (wildcard_import)) @import
(call function: (identifier) @call.name)
(call function: (attribute attribute: (identifier) @call.name))
"""

_JS_COMMON = r"""
(function_declaration name: (identifier) @name) @definition.function
(generator_function_declaration name: (identifier) @name) @definition.function
(method_definition name: (property_identifier) @name) @definition.method
(variable_declarator name: (identifier) @name value: [(arrow_function) (function_expression)]) @definition.function
(import_statement source: (string (string_fragment) @import.module)) @import
(import_statement (import_clause (identifier) @import.name) source: (string (string_fragment) @import.module)) @import
(import_statement (import_clause (named_imports (import_specifier name: (_) @import.name))) source: (string (string_fragment) @import.module)) @import
(import_statement (import_clause (namespace_import (identifier) @import.alias)) source: (string (string_fragment) @import.module)) @import
(call_expression function: (identifier) @_req arguments: (arguments (string (string_fragment) @import.module)) (#eq? @_req "require")) @import
(call_expression function: (identifier) @call.name)
(call_expression function: (member_expression property: (property_identifier) @call.name))
(new_expression constructor: (identifier) @call.name)
"""

JS = _JS_COMMON + r"""
(class_declaration name: (identifier) @name) @definition.class
"""

TS = _JS_COMMON + r"""
(class_declaration name: (type_identifier) @name) @definition.class
(abstract_class_declaration name: (type_identifier) @name) @definition.class
(interface_declaration name: (type_identifier) @name) @definition.interface
(type_alias_declaration name: (type_identifier) @name) @definition.type
(enum_declaration name: (identifier) @name) @definition.enum
(abstract_method_signature name: (property_identifier) @name) @definition.method
(method_signature name: (property_identifier) @name) @definition.method
"""

GO = r"""
(function_declaration name: (identifier) @name) @definition.function
(method_declaration receiver: (parameter_list (parameter_declaration type: [(type_identifier) @receiver (pointer_type (type_identifier) @receiver)])) name: (field_identifier) @name) @definition.method
(type_spec name: (type_identifier) @name type: (struct_type)) @definition.struct
(type_spec name: (type_identifier) @name type: (interface_type)) @definition.interface
(type_spec name: (type_identifier) @name) @definition.type
(import_spec path: (interpreted_string_literal) @import.module) @import
(import_spec name: (package_identifier) @import.alias path: (interpreted_string_literal) @import.module) @import
(call_expression function: (identifier) @call.name)
(call_expression function: (selector_expression field: (field_identifier) @call.name))
"""

RUST = r"""
(struct_item name: (type_identifier) @name) @definition.struct
(enum_item name: (type_identifier) @name) @definition.enum
(trait_item name: (type_identifier) @name) @definition.trait
(type_item name: (type_identifier) @name) @definition.type
(mod_item name: (identifier) @name) @definition.module
(function_item name: (identifier) @name) @definition.function
(trait_item body: (declaration_list (function_signature_item name: (identifier) @name) @definition.method))
(impl_item type: [(type_identifier) @receiver (generic_type type: (type_identifier) @receiver)] body: (declaration_list (function_item name: (identifier) @name) @definition.method))
(use_declaration argument: (_) @import.module) @import
(call_expression function: (identifier) @call.name)
(call_expression function: (scoped_identifier name: (identifier) @call.name))
(call_expression function: (field_expression field: (field_identifier) @call.name))
"""

JAVA = r"""
(class_declaration name: (identifier) @name) @definition.class
(interface_declaration name: (identifier) @name) @definition.interface
(enum_declaration name: (identifier) @name) @definition.enum
(record_declaration name: (identifier) @name) @definition.class
(method_declaration name: (identifier) @name) @definition.method
(constructor_declaration name: (identifier) @name) @definition.method
(import_declaration (scoped_identifier) @import.module) @import
(method_invocation name: (identifier) @call.name)
(object_creation_expression type: (type_identifier) @call.name)
"""

CURATED: dict[str, str] = {"python": PY, "javascript": JS, "typescript": TS, "tsx": TS, "go": GO, "rust": RUST,
                           "java": JAVA}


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
    query: ts.Query | None
    query_source: str        # curated | tags.scm | none
    curated_imports: bool
    fingerprint: str         # grammar version + query hash: cache entries from another extractor are re-parsed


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


def _load_source(src: Source) -> Loaded | None:
    try:
        if src.origin == "language-pack":
            import tree_sitter_language_pack as pack
            lang = pack.get_language(src.key)
        else:
            lang = ts.Language(getattr(importlib.import_module(src.module), src.func)())
    except Exception:
        return None
    query, qsrc, text = None, "none", ""
    for kind in ("curated", "tags.scm"):
        text_try = CURATED.get(src.key) if kind == "curated" else _tags_query(src)
        if not text_try:
            continue
        try:
            query, qsrc, text = ts.Query(lang, text_try), kind, text_try
            break
        except Exception:  # e.g. a tags.scm using a regex dialect py-tree-sitter rejects
            continue
    fp = f"{src.origin}:{src.version}:{qsrc}:{hashlib.sha1(text.encode()).hexdigest()[:10]}"
    return Loaded(src, lang, query, qsrc, qsrc == "curated", fp)


@lru_cache(maxsize=None)
def load(key: str) -> Loaded | None:
    """Load once. Takes the first source whose grammar yields a symbol query (a package without tags.scm
    falls through to the pack's grammar+query); if none has a query, the first loadable grammar."""
    fallback = None
    for src in discover().get(norm(key), []):
        loaded = _load_source(src)
        if loaded and loaded.query is not None:
            return loaded
        fallback = fallback or loaded
    return fallback


def available() -> dict[str, int | list[str]]:
    """Cheap capability summary (no grammar is loaded)."""
    reg = discover()
    origins: dict[str, int] = {}
    for srcs in reg.values():
        for s in srcs:
            o = s.origin if s.origin == "language-pack" else "packages"
            origins[o] = origins.get(o, 0) + 1
    return {"grammars": len(reg), **origins, "curated_overlays": sorted(CURATED)}
