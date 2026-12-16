"""Shared state and the typed contracts exchanged between the Scout Explorer nodes.

Every node reads the ScoutState and returns a partial update holding its own output model. Models are
pydantic, so node boundaries are validated; lists that several nodes append to (history, errors, warnings)
use LangGraph reducers. Paths are repository-relative with "/"; lines are 1-based and inclusive.
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional, TypedDict

from pydantic import BaseModel, Field

TaskType = Literal["locate_code", "identify_symbols", "trace_execution", "understand_dependencies",
                   "investigate_architecture", "investigate_history", "explain_behavior"]
Engine = Literal["discovery", "structural", "knowledge", "retrieval"]
Capability = Literal["repository_discovery", "code_search", "language_detection", "framework_detection",
                     "code_parsing", "structural_search", "symbol_intelligence", "knowledge_graph",
                     "codebase_memory", "graph_algorithms", "semantic_retrieval", "metadata_storage",
                     "incremental_indexing", "git_intelligence", "evidence_validation"]
ENGINE_ORDER: list[str] = ["discovery", "structural", "knowledge", "retrieval"]


class ScoutConfig(BaseModel):
    """Budgets and switches. Defaults keep one exploration in minutes on a laptop."""
    use_llm: bool = True
    max_revisits_per_engine: int = 2      # feedback loops into one engine
    max_validation_cycles: int = 2        # validator -> engine -> ... -> validator rounds
    max_relevant_files: int = 30
    max_files_to_parse: int = 60
    max_target_symbols: int = 8
    max_evidence: int = 40
    graph_build_max_files: int = 2500     # build a knowledge graph (graphify) only up to this many files
    semantic_index_max_files: int = 3000  # embed code (OpenAI API) only up to this many code files
    memory_index_max_files: int = 20000   # codebase-memory indexing is fast; bound it anyway
    lsp_timeout: float = 60.0
    max_gaps: int = 16                    # candidate gaps per round; the investigator prioritises them
    max_investigations: int = 2           # gap-investigator rounds (LLM + tools), only when gaps exist
    max_investigation_tool_calls: int = 8 # tool calls per investigator round


# ---------- node 1 ----------
class TaskContext(BaseModel):
    request: str
    objective: str
    task_types: list[TaskType]
    requirements: list[str] = []
    constraints: list[str] = []
    expected_outcome: str = ""
    keywords: list[str] = []          # terms worth a text search
    symbols: list[str] = []           # identifiers named or clearly implied by the request
    file_hints: list[str] = []        # paths or globs mentioned (verified to exist)
    technologies: list[str] = []
    entry_points: list[str] = []
    search_queries: list[str] = []    # natural-language queries for semantic retrieval
    scope: list[str] = []             # repository-relative folders to stay in; [] = whole repository
    source: Literal["llm", "heuristic"] = "heuristic"


# ---------- node 2 ----------
class RepoProfile(BaseModel):
    root: str
    file_count: int
    is_git: bool
    top_dirs: list[str] = []
    embeddings_available: bool = False   # an OpenAI key for semantic retrieval
    metadata_db: bool = False            # a metadata_storage database already exists (reusable)
    language_servers: list[str] = []     # languages with an installed LSP server


class PlanStep(BaseModel):
    engine: Literal["discovery", "structural", "knowledge", "retrieval", "validation"]
    capability: Capability
    operation: str
    reason: str
    depends_on: list[Capability] = []
    fallback: list[Capability] = []


class ExplorationPlan(BaseModel):
    steps: list[PlanStep]
    engines: list[Engine]                       # engines to run, in order
    skipped: dict[str, str] = {}                # capability -> why it is not used
    profile: RepoProfile

    def uses(self, engine: str, capability: str) -> bool:
        return any(s.engine == engine and s.capability == capability for s in self.steps)

    def step(self, engine: str, capability: str) -> Optional[PlanStep]:
        return next((s for s in self.steps if s.engine == engine and s.capability == capability), None)


# ---------- shared pieces ----------
GapKind = Literal["definition", "callee", "dependency", "callers", "execution_path"]

class FileRef(BaseModel):
    path: str
    score: float
    reasons: list[str] = []


class TextHit(BaseModel):
    path: str
    line: int
    text: str
    term: str


class SymbolDef(BaseModel):
    name: str
    kind: str
    path: str
    start_line: int
    end_line: int
    container: Optional[str] = None
    source: Capability


class Relationship(BaseModel):
    src: str                    # symbol or file
    dst: str
    kind: str                   # calls, imports, references, inherits, depends_on, co_changes, ...
    path: Optional[str] = None  # where the relationship is visible in code
    line: Optional[int] = None
    source: Capability
    confidence: Optional[str] = None


class Need(BaseModel):
    """A request for more exploration: which engine, why, and what to look for."""
    engine: Engine
    reason: str
    targets: list[str] = []


# ---------- node 3 ----------
class DiscoveryResult(BaseModel):
    file_count: int
    directories: dict[str, int] = {}           # top-level folder -> files
    languages: list[dict] = []                 # language, files, bytes, percentage
    frameworks: list[dict] = []                # name, category, language, confidence, evidence
    manifests: list[str] = []
    entry_points: list[str] = []               # candidates from manifests and conventional names
    relevant_files: list[FileRef] = []
    text_hits: list[TextHit] = []
    git: Optional[dict] = None                 # summary
    recent_commits: list[dict] = []
    changes_since_last_run: Optional[dict] = None


# ---------- node 4 ----------
class StructuralResult(BaseModel):
    files_parsed: list[str] = []
    parse_failures: list[str] = []
    definitions: list[SymbolDef] = []
    imports: list[Relationship] = []
    references: list[Relationship] = []        # symbol use sites (with enclosing symbol as src)
    call_chains: list[list[str]] = []          # caller paths ending at a target symbol
    resolved: dict[str, bool] = {}             # target symbol -> definition found


# ---------- node 5 ----------
class KnowledgeResult(BaseModel):
    relationships: list[Relationship] = []
    architecture: list[dict] = []              # modules / communities with files and key members
    metrics: dict = {}                         # central files, cycles, coupling, impact
    memory_project: Optional[str] = None
    reused: list[str] = []                     # knowledge reused instead of rebuilt


# ---------- node 6 ----------
class EvidenceItem(BaseModel):
    id: str
    kind: Literal["code", "definition", "reference", "relationship", "file", "framework", "history"]
    claim: str                                 # what this evidence shows
    path: Optional[str] = None
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    snippet: Optional[str] = None
    symbol: Optional[str] = None
    sources: list[Capability] = []
    score: float = 0.0
    status: Optional[str] = None               # set by the validator (evidence_validation statuses)
    confidence: Optional[float] = None


class RetrievalResult(BaseModel):
    items: list[EvidenceItem] = []
    queries: list[str] = []
    needs: list[Need] = []


# ---------- node 7 ----------
class Gap(BaseModel):
    """One specific piece of missing evidence, e.g. the body of a function that validated code calls."""
    id: str                                    # "<kind>:<symbol>", stable across rounds
    kind: GapKind
    symbol: str
    reason: str                                # why it matters, with the evidence that raised it
    hint_path: Optional[str] = None            # where it is probably defined, when known
    raised_by: list[str] = []                  # evidence ids that raised the gap


class ValidatedEvidence(BaseModel):
    items: list[EvidenceItem] = []             # accepted, best first
    rejected: list[dict] = []                  # id, path, reason
    coverage: dict[str, bool] = {}             # requirement -> satisfied
    sufficient: bool = False
    missing: list[Need] = []
    gaps: list[Gap] = []                       # open gaps, most important first


class InvestigationResult(BaseModel):
    """What the gap investigator found, accumulated over its rounds. Items are re-validated like all evidence."""
    items: list[EvidenceItem] = []
    steps: list[str] = []                      # tool calls and what they observed, in order
    calls: list[str] = []                      # tool+arguments keys already executed (never repeated)
    tool_calls: int = 0                        # executed tool calls, all rounds
    observations: int = 0                      # observation ids used so far
    observed: dict[str, dict] = {}             # observation id -> location and claim, all rounds
    resolved: dict[str, list[str]] = {}        # gap id -> evidence ids the investigator cites
    unresolved: dict[str, str] = {}            # gap id -> why it was not established


# ---------- node 8 ----------
class Finding(BaseModel):
    statement: str
    evidence_ids: list[str]


class FlowStep(BaseModel):
    step: str
    evidence_ids: list[str]


class ScoutReport(BaseModel):
    request: str
    objective: str
    task_types: list[str]
    summary: str
    findings: list[Finding] = []
    execution_flow: list[FlowStep] = []
    relevant_files: list[dict] = []            # path, why, evidence_ids
    symbols: list[dict] = []                   # name, kind, path, lines
    relationships: list[dict] = []
    architecture: dict = {}                    # languages, frameworks, modules, entry points
    evidence: list[EvidenceItem] = []
    missing_context: list[str] = []
    limitations: list[str] = []
    exploration: dict = {}                     # engines run, capabilities used, cycles, errors
    written_by: Literal["llm", "deterministic"] = "deterministic"


class ScoutState(TypedDict, total=False):
    request: str
    root: str
    config: ScoutConfig
    task: TaskContext
    plan: ExplorationPlan
    discovery: DiscoveryResult
    structural: StructuralResult
    knowledge: KnowledgeResult
    retrieval: RetrievalResult
    validated: ValidatedEvidence
    report: ScoutReport
    pending: list[Need]                        # needs being served by the current revisit
    revisiting: bool                           # an engine runs again because of a Need
    retries: dict[str, int]                    # engine -> revisits so far
    cycles: int                                # validation rounds so far
    tried: Annotated[list[str], operator.add]  # "engine:targets" already revisited (never asked twice)
    investigation: InvestigationResult
    investigate: bool                          # route the next step to the gap investigator
    investigations: int                        # gap-investigator rounds so far
    history: Annotated[list[str], operator.add]
    capabilities_used: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
