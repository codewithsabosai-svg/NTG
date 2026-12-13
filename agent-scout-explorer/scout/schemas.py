"""Data contracts shared by every phase. Stable: later phases add keys, never rename these."""
from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict


@dataclass
class Limits:
    max_files: int = 50_000
    max_depth: int = 32
    timeout_seconds: float = 60.0
    sniff_bytes: int = 4096           # bytes read from ambiguous/unmatched files for content detection
    max_sniff_files: int = 2_000
    max_manifest_bytes: int = 256_000
    hierarchy_depth: int = 3          # depth of the compact tree
    compact_list_limit: int = 25      # cap on any list placed in the compact (LLM) context
    extra_excludes: list[str] = field(default_factory=list)  # gitignore-style patterns
    content_classifier: bool = True   # use Magika for unknown/ambiguous files when installed


@dataclass
class Mission:
    mission_id: str
    objective: str                    # verbatim user objective, preserved for later phases
    repo_path: str                    # normalized absolute path (the read-only boundary)
    valid: bool
    created_at: str
    read_only: bool = True


@dataclass(frozen=True)
class Evidence:
    """Provenance for a finding: where it came from and how it was derived."""
    path: str                         # repository-relative POSIX path ("." = root)
    method: str                       # e.g. filename_match, extension_map, shebang, manifest_parse
    detail: str = ""


@dataclass(frozen=True)
class FileVersion:
    """Change-detection metadata, separate from the inventory identity (path + size fingerprint)."""
    size: int
    mtime_ns: int
    file_id: str | None = None        # "dev:ino" when the platform reports it (not from Windows scandir)

    @classmethod
    def from_stat(cls, st) -> "FileVersion":
        return cls(st.st_size, st.st_mtime_ns, f"{st.st_dev}:{st.st_ino}" if st.st_ino else None)

    def same_as(self, other: "FileVersion | None") -> bool:
        if other is None:
            return False
        ids = self.file_id is None or other.file_id is None or self.file_id == other.file_id
        return self.size == other.size and self.mtime_ns == other.mtime_ns and ids


@dataclass
class FileEntry:
    path: str                         # repository-relative POSIX path
    size: int
    ext: str                          # lowercase, including dot; "" if none
    version: FileVersion | None = None


@dataclass
class SkippedEntry:
    path: str
    reason: str                       # excluded_dir | ignored | sensitive | binary | symlink | junction | permission_denied | depth_limit | error


@dataclass
class Inventory:
    """Single source of truth for discovery. Built once; downstream nodes never rescan."""
    root: str
    fingerprint: str                  # sha256 over (path, size): stable inventory reference
    is_git: bool
    git: dict[str, Any]
    files: list[FileEntry]
    dirs: list[str]
    skipped: list[SkippedEntry]
    truncated: bool
    truncation_reason: str | None
    elapsed_seconds: float


@dataclass
class DirectoryReport:
    tree: dict[str, Any]              # compact hierarchy to Limits.hierarchy_depth
    significant: list[dict[str, Any]] # {path, role, files, evidence}
    container_dirs: list[dict[str, Any]]  # dirs whose children look like separate projects
    file_counts: dict[str, int]       # recursive file count per directory (internal detail)


@dataclass
class LanguageStat:
    language: str
    kind: str                         # programming | markup | config | data | documentation
    files: int
    bytes: int
    share: float                      # fraction of bytes within its kind
    evidence: list[Evidence]


@dataclass
class LanguageReport:
    primary: str | None
    secondary: list[str]
    stats: list[LanguageStat]
    unknown: dict[str, int]           # ext (or filename) -> count
    ambiguous: list[dict[str, Any]]   # {ext, candidates, files, resolved_as: {lang: n}, methods: {method: n}}
    sniffed_files: int
    by_file: dict[str, tuple[str, str]] = field(default_factory=dict)  # path -> (language, kind); internal only
    aliases: dict[str, list[str]] = field(default_factory=dict)  # language -> normalized aliases (filters, grammar matching)
    detectors: dict[str, Any] = field(default_factory=dict)      # detection layers and versions used


@dataclass
class Manifest:
    path: str
    ecosystem: str
    kind: str                         # dependency | lockfile | build | workspace | config
    project_root: str                 # directory the manifest belongs to
    metadata: dict[str, Any]
    parse_error: str | None
    evidence: list[Evidence]


@dataclass
class ManifestReport:
    manifests: list[Manifest]
    ecosystems: list[str]             # confirmed: a manifest exists
    frameworks: list[dict[str, Any]]  # inferred: {name, ecosystem, confidence, evidence}
    project_roots: list[dict[str, Any]]
    workspaces: list[dict[str, Any]]


def _merge(a: dict, b: dict) -> dict:
    return {**a, **b}


class ScoutState(TypedDict, total=False):
    """LangGraph shared state. Parallel nodes write disjoint keys; lists/dicts below merge."""
    objective: str
    repo_path: str
    limits: Limits
    mission: Mission
    inventory: Inventory
    directories: DirectoryReport
    languages: LanguageReport
    manifests: ManifestReport
    context: dict[str, Any]           # {"internal": ..., "compact": ...}
    warnings: Annotated[list[str], operator.add]
    errors: Annotated[list[dict[str, str]], operator.add]   # {node, error}
    node_timings: Annotated[dict[str, float], _merge]
