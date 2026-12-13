"""Phase 2 contracts: requests, results, budgets and retrieval evidence. Engine-agnostic."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from ..schemas import FileVersion

SearchStatus = Literal["ok", "no_match", "incomplete", "failed", "empty_scope"]
Verification = Literal["verified", "verified_file_changed", "stale", "unverified"]


@dataclass
class RetrievalLimits:
    # search
    max_patterns: int = 20
    max_pattern_chars: int = 1_000
    max_returned_matches: int = 200        # unique (path, line) matches across all patterns and batches
    max_processed_matches: int = 5_000     # raw match events, counted before deduplication
    max_matches_per_file: int = 20         # passed to rg --max-count AND enforced across patterns
    max_output_bytes: int = 8_000_000      # cumulative rg stdout across patterns and batches
    max_event_bytes: int = 256_000         # one JSON event; rg ignores --max-columns in --json mode
    max_stderr_bytes: int = 16_000
    timeout_seconds: float = 30.0          # cumulative wall-clock for a request (or shared budget)
    max_cmdline_chars: int = 24_000        # Windows hard limit is 32_767
    max_search_file_bytes: int = 4_000_000
    max_preview_chars: int = 240
    # excerpts
    context_lines: int = 3
    max_lines_per_excerpt: int = 80
    max_line_chars: int = 500
    max_bytes_per_excerpt: int = 32_000
    max_chars_per_excerpt: int = 16_000
    max_total_excerpt_bytes: int = 200_000
    max_total_excerpt_chars: int = 100_000
    max_total_excerpt_tokens: int = 25_000
    max_scan_bytes: int = 16_000_000       # I/O cap when streaming to an explicit line range
    back_window_bytes: int = 64_000        # bytes read backwards from a match offset for leading context
    excerpts_per_retrieve: int = 20        # matches turned into excerpts by retrieve()
    # compact (LLM-facing) context
    compact_match_limit: int = 30
    compact_token_budget: int = 3_000


def estimate_tokens(chars: int) -> int:
    # shortcut: chars/4 heuristic, swap for a real tokenizer when a model is chosen in Phase 3.
    return (chars + 3) // 4


class Budget:
    """Cumulative resource budget. Pass one instance to several calls to share it (e.g. per mission)."""

    def __init__(self, limits: RetrievalLimits):
        self.limits = limits
        self.deadline = time.monotonic() + limits.timeout_seconds
        self.processed_matches = 0
        self.returned_matches = 0
        self.output_bytes = 0
        self.excerpt_bytes = 0
        self.excerpt_chars = 0
        self.excerpt_tokens = 0
        self.reasons: list[str] = []

    def remaining_seconds(self) -> float:
        return self.deadline - time.monotonic()

    def stop_reason(self) -> str | None:
        lim = self.limits
        if self.remaining_seconds() <= 0:
            return "timeout"
        if self.returned_matches >= lim.max_returned_matches:
            return "max_returned_matches"
        if self.processed_matches >= lim.max_processed_matches:
            return "max_processed_matches"
        if self.output_bytes >= lim.max_output_bytes:
            return "max_output_bytes"
        return None

    def note(self, reason: str) -> None:
        if reason not in self.reasons:
            self.reasons.append(reason)

    def snapshot(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("processed_matches", "returned_matches", "output_bytes",
                                              "excerpt_bytes", "excerpt_chars", "excerpt_tokens")} | {
            "remaining_seconds": round(max(self.remaining_seconds(), 0.0), 3)}


@dataclass
class FileFilter:
    paths: list[str] = field(default_factory=list)        # exact repo-relative files
    directories: list[str] = field(default_factory=list)  # repo-relative directory prefixes
    include: list[str] = field(default_factory=list)      # gitignore-style patterns
    exclude: list[str] = field(default_factory=list)
    project_root: str | None = None                       # "." or a Phase 1 project root
    exclude_nested_projects: bool = True
    languages: list[str] = field(default_factory=list)    # case-insensitive, e.g. "Python"
    extensions: list[str] = field(default_factory=list)   # ".py" or "py"
    categories: list[str] = field(default_factory=list)   # programming | markup | config | data | documentation | unknown
    min_size: int | None = None
    max_size: int | None = None


@dataclass
class EligibleFile:
    path: str
    size: int
    language: str | None
    category: str
    version: FileVersion | None           # inventory-time version


@dataclass
class FilterResult:
    files: list[EligibleFile]
    inventory_files: int
    inventory_complete: bool
    excluded: dict[str, int]              # reason -> count, for this filter
    errors: list[str]                     # invalid scope: result is empty, never silently widened
    warnings: list[str] = field(default_factory=list)


@dataclass
class SearchRequest:
    patterns: list[str]
    request_id: str = ""                  # filled deterministically if empty
    mode: Literal["literal", "regex"] = "literal"
    case: Literal["sensitive", "insensitive", "smart"] = "sensitive"
    filters: FileFilter = field(default_factory=FileFilter)
    engine_options: dict[str, Any] = field(default_factory=dict)  # engine-specific, validated by the engine
    max_returned_matches: int | None = None                       # tighter than limits, never looser
    timeout_seconds: float | None = None


@dataclass(frozen=True)
class RetrievalEvidence:
    """Provenance for a retrieved fact; extends Phase 1 Evidence with location and version."""
    request_id: str
    path: str
    method: str                            # ripgrep_json | excerpt_match_offset | excerpt_line_range
    patterns: tuple[str, ...] = ()
    line: int | None = None
    byte_offset: int | None = None         # absolute offset of the matched line start
    span: tuple[int, int] | None = None    # byte span of the first submatch within the line
    excerpt_lines: tuple[int, int] | None = None
    file_version: FileVersion | None = None
    status: str = ""                       # verification or search status at the time of recording


@dataclass
class SubMatch:
    start: int                             # byte offsets within the line
    end: int
    char_start: int                        # character offsets within the decoded line
    char_end: int
    text: str


@dataclass
class SearchMatch:
    match_id: str
    request_id: str
    path: str
    line: int
    byte_offset: int                       # absolute offset of the line start
    line_sha1: str                         # of the raw line bytes reported by the engine
    submatches: list[SubMatch]
    patterns: list[str]
    preview: str
    preview_truncated: bool
    language: str | None
    category: str
    file_version: FileVersion | None       # version validated right before searching
    file_changed_since_inventory: bool
    signals: dict[str, Any]                # heuristic only, never semantic relevance
    evidence: RetrievalEvidence


@dataclass
class BatchReport:
    pattern: str
    index: int
    files: int
    status: str                            # completed | partial_error | killed | failed | not_run
    reason: str | None = None
    stderr: str = ""


@dataclass
class SearchCoverage:
    inventory_files: int
    inventory_complete: bool
    eligible_files: int                    # after filters, before revalidation
    skipped_files: dict[str, int]          # reason -> unique files (revalidation failures, binary content, search errors)
    searched_files: int                    # files whose batch completed for every pattern
    partially_searched_files: int          # completed for some patterns only
    not_searched_files: int
    changed_since_inventory: int
    batches: dict[str, int]                # status -> count
    truncation_reasons: list[str]


@dataclass
class SearchResult:
    request_id: str
    request: SearchRequest
    status: SearchStatus
    matches: list[SearchMatch]
    coverage: SearchCoverage
    engine: dict[str, Any]
    batches: list[BatchReport]
    budget: dict[str, Any]
    warnings: list[str]
    errors: list[dict[str, str]]           # {code, message}
    elapsed_seconds: float


@dataclass
class ExcerptRequest:
    path: str
    start_line: int | None = None          # explicit range (1-based, inclusive) ...
    end_line: int | None = None
    match_id: str | None = None            # ... or centred on a match
    context_lines: int | None = None


@dataclass
class Excerpt:
    excerpt_id: str
    path: str
    start_line: int
    end_line: int
    text: str
    sha256: str                            # of the raw bytes returned
    method: str
    match_ids: list[str]
    verification: Verification
    verification_detail: list[dict[str, Any]]  # per anchored match: {match_id, status, checks}
    file_version: FileVersion | None
    file_changed_since_inventory: bool
    truncated: list[str]                   # reasons: max_lines | max_bytes | max_chars | long_line | back_window | eof
    encoding_errors: bool
    est_tokens: int
    evidence: RetrievalEvidence


@dataclass
class ExcerptResult:
    excerpts: list[Excerpt]
    failures: list[dict[str, Any]]         # {request, code, message}
    budget: dict[str, Any]
    truncation_reasons: list[str]


@dataclass
class RetrievalResult:
    search: SearchResult
    excerpts: ExcerptResult
    compact: dict[str, Any]


@dataclass
class RawMatch:
    """Engine-neutral match as produced by an adapter, before normalization."""
    path: str
    line: int
    byte_offset: int
    line_bytes: bytes
    spans: list[tuple[int, int]]
    pattern: str


class SearchEngine(Protocol):
    """Adapter boundary. ripgrep today; ast-grep / Tree-sitter engines implement the same call."""
    name: str

    def capabilities(self) -> dict[str, Any]: ...

    def run(self, request: SearchRequest, files: list[EligibleFile], budget: Budget,
            revalidate, returned_cap: int | None = None) -> "EngineOutcome": ...


@dataclass
class EngineOutcome:
    matches: list[RawMatch]
    batches: list[BatchReport]
    searched: dict[str, set[str]]          # pattern -> files whose batch completed
    skipped: dict[str, str]                # path -> revalidation reason
    versions: dict[str, FileVersion]       # path -> version validated before searching
    changed: set[str]
    binary_files: set[str]
    errors: list[dict[str, str]]
    warnings: list[str]
