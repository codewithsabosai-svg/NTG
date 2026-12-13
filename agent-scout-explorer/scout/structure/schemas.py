"""Phase 3 contracts: symbols, imports, calls, dependency edges, references, index limits."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ..schemas import FileVersion

ParseStatus = Literal["ok", "partial", "too_large", "unsupported", "grammar_missing", "timeout", "failed", "unreadable"]
EdgeKind = Literal["internal", "external", "unresolved"]   # standard libraries are external, undeclared


@dataclass
class StructureLimits:
    max_files: int = 20_000
    max_file_bytes: int = 1_000_000       # larger files are not parsed (status too_large)
    parse_timeout_ms: int = 2_000         # per file
    timeout_seconds: float = 120.0        # whole build/update
    max_symbols_per_file: int = 5_000
    max_imports_per_file: int = 2_000
    max_calls_per_file: int = 20_000
    max_signature_chars: int = 200
    max_references: int = 500
    compact_limit: int = 40


@dataclass(frozen=True)
class Location:
    """1-based lines, 0-based byte columns; byte offsets are absolute within the file."""
    start_line: int
    start_col: int
    end_line: int
    end_col: int
    start_byte: int
    end_byte: int


@dataclass
class Symbol:
    symbol_id: str                         # stable across edits elsewhere in the file: path + qualified name + kind + ordinal
    name: str
    qualified_name: str                    # Parent.child (receiver for Go/Rust methods)
    kind: str                              # class | function | method | interface | struct | enum | trait | type | module
    path: str
    language: str                          # grammar key
    location: Location                     # whole definition
    name_location: Location                # the name token
    parent_id: str | None
    exported: bool | None                  # None: the language has no known export convention
    signature: str                         # first line of the definition, bounded


@dataclass
class Import:
    path: str
    module: str                            # as written (quotes stripped)
    names: list[str]
    aliases: list[str]
    line: int
    location: Location
    anchor: str = ""                       # leading keyword segment (crate/self/super): resolve from the importer


@dataclass
class Call:
    path: str
    name: str
    caller_id: str | None                  # innermost enclosing symbol; None = module level
    line: int
    col: int


@dataclass
class FileStructure:
    path: str
    language: str | None                   # grammar key
    status: ParseStatus
    version: FileVersion | None
    sha256: str | None
    error_nodes: int                       # ERROR/MISSING nodes: >0 means extraction is partial
    symbols: list[Symbol] = field(default_factory=list)
    imports: list[Import] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)
    truncated: list[str] = field(default_factory=list)  # symbols | imports | calls
    detail: str = ""
    grammar_fp: str = ""                   # grammar version + query hash: entries from another extractor are re-parsed


@dataclass
class DependencyEdge:
    source: str                            # importing file
    module: str
    kind: EdgeKind
    target: str | None                     # internal: repo-relative file or package directory
    package: str | None                    # external: declared dependency, or the module's first segment
    line: int
    method: str                            # relative | anchored | workspace_package | path_search | declared_dependency | not_in_repository
    declared: bool | None = None           # external: found in the nearest manifest's dependencies
    names: list[str] = field(default_factory=list)  # imported names (decide which files a directory import reaches)


@dataclass
class IndexStats:
    files_considered: int
    parsed: int
    reused: int                            # unchanged since the previous build or cache: not re-read or re-parsed
    rehashed_unchanged: int                # metadata changed, content identical: not re-parsed
    removed: int
    by_status: dict[str, int]
    skipped: dict[str, int]                # revalidation failures
    truncated: bool
    truncation_reason: str | None
    elapsed_seconds: float
    grammars: dict[str, Any]               # {discovered: summary, used: {key: {origin, version, query, files}}}


@dataclass
class Reference:
    path: str
    line: int
    col: int                               # byte column
    kind: str                              # call | import | type | attribute | identifier | definition
    confidence: str                        # same_file | import_linked | reexport_linked | name_only | textual (unparsed language)
    preview: str
    match_id: str                          # Phase 2 match it came from (excerpts / provenance)
    node_type: str | None


@dataclass
class ReferenceResult:
    name: str
    symbol_id: str | None
    references: list[Reference]
    excluded: dict[str, int]               # comment | string | other_identifier | stale
    search_status: str                     # Phase 2 status of the candidate search
    search_coverage: dict[str, Any]
    truncated: bool
    note: str = ("name-based: syntactic filtering only, no type/scope resolution; "
                 "confidence reflects file/import linkage, not semantic proof")
