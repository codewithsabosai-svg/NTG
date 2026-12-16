"""Node 2 - Exploration Strategy: TaskContext (+ a cheap repository profile) -> ExplorationPlan.

Rules, not a model: which capabilities run follows from the task types, whether symbols were named, and
what the repository offers (size, git, language servers, an embeddings key, indexes built by earlier runs).
Every selected step says why and what to fall back to; every capability left out says why, so the report
can show what was not explored. Expensive operations (knowledge-graph build, semantic indexing) are bounded
by repository size from ScoutConfig.
"""
from __future__ import annotations

import shutil

from llm import env_settings
from metadata_storage import default_db_path
from nodes.common import NodeRun
from repository_discovery import VENDORED_DIRS, discover, in_git_repo
from state import ENGINE_ORDER, ExplorationPlan, PlanStep, RepoProfile, ScoutState
from symbol_intelligence import SERVERS

_ALL = ["repository_discovery", "code_search", "language_detection", "framework_detection", "code_parsing",
        "structural_search", "symbol_intelligence", "knowledge_graph", "codebase_memory", "graph_algorithms",
        "semantic_retrieval", "metadata_storage", "incremental_indexing", "git_intelligence", "evidence_validation"]


def profile(root: str) -> RepoProfile:
    files = discover(root, kind="file", exclude=VENDORED_DIRS, hidden=True)
    return RepoProfile(root=root, file_count=len(files), is_git=in_git_repo(root),
                       top_dirs=sorted({f.split("/")[0] for f in files if "/" in f})[:40],
                       embeddings_available=bool(env_settings()["api_key"]),
                       metadata_db=default_db_path(root).exists(),
                       language_servers=sorted(lang for lang, cmd in SERVERS.items() if shutil.which(cmd[0])))


def plan_for(task, prof: RepoProfile, cfg) -> ExplorationPlan:
    T = set(task.task_types)
    has_symbols, has_terms = bool(task.symbols), bool(task.symbols or task.keywords)
    relations = T & {"trace_execution", "understand_dependencies", "investigate_architecture"}
    symbol_work = has_symbols and bool(T & {"identify_symbols", "trace_execution", "understand_dependencies",
                                            "explain_behavior", "locate_code"})
    steps: list[PlanStep] = []
    skipped: dict[str, str] = {}

    def add(engine, cap, op, reason, depends_on=(), fallback=()):
        steps.append(PlanStep(engine=engine, capability=cap, operation=op, reason=reason,
                              depends_on=list(depends_on), fallback=list(fallback)))

    # discovery
    add("discovery", "repository_discovery", "inventory files and folders; resolve file hints",
        "every exploration needs the repository's shape")
    add("discovery", "language_detection", "language breakdown",
        "parsers, language servers and structural patterns are chosen per language")
    if T & {"investigate_architecture", "explain_behavior", "trace_execution"} or task.technologies or task.entry_points:
        add("discovery", "framework_detection", "frameworks from manifests, config, folders and code",
            "the request concerns architecture, behaviour or named technologies")
    else:
        skipped["framework_detection"] = "the request does not depend on frameworks"
    if has_terms:
        add("discovery", "code_search", "rank files by symbol and keyword hits",
            "the request names symbols or terms", fallback=["repository_discovery"])
    if prof.is_git and (T & {"investigate_history"}):
        add("discovery", "git_intelligence", "history of the relevant files and recent commits",
            "the request asks about changes over time", depends_on=["code_search"])
    elif prof.is_git:
        skipped["git_intelligence"] = "no history question"
    else:
        skipped["git_intelligence"] = "not a git repository"
    persist = relations or prof.metadata_db
    if persist:
        add("discovery", "metadata_storage", "file inventory with content hashes",
            "relationships are needed and are persisted for later runs" if relations else "an earlier run's metadata exists")
        add("discovery", "incremental_indexing", "files changed since the previous exploration",
            "stale indexes are refreshed only where files changed", depends_on=["metadata_storage"])
    else:
        skipped["metadata_storage"] = skipped["incremental_indexing"] = "no relationship work and no earlier index"

    # structural
    add("structural", "code_parsing", "definitions and imports of the relevant files",
        "symbols and structure come from syntax trees", depends_on=["repository_discovery"])
    servers = set(prof.language_servers)
    if symbol_work and servers:
        add("structural", "symbol_intelligence", "references of the target symbols (LSP)",
            "precise, type-aware references", depends_on=["code_parsing"], fallback=["structural_search", "code_search"])
    elif symbol_work:
        skipped["symbol_intelligence"] = "no language server installed"
    else:
        skipped["symbol_intelligence"] = "no symbols to resolve"
    if has_symbols and T & {"trace_execution", "understand_dependencies", "identify_symbols", "explain_behavior"}:
        add("structural", "structural_search", "call sites of the target symbols (syntax-aware)",
            "finds uses in every language, including those without a language server",
            depends_on=["language_detection"], fallback=["code_search"])
    else:
        skipped["structural_search"] = "no symbol whose uses matter"
    if has_symbols and T & {"trace_execution", "understand_dependencies"}:
        add("structural", "graph_algorithms", "caller chains ending at the targets",
            "execution paths are paths in the call graph", depends_on=["symbol_intelligence", "structural_search"])

    # knowledge
    if relations:
        add("knowledge", "codebase_memory", "persistent call graph: callers/callees, architecture",
            "reuses an index across runs; fast to (re)build", fallback=["knowledge_graph"])
        if T & {"investigate_architecture", "understand_dependencies"} and (
                prof.file_count <= cfg.graph_build_max_files or prof.metadata_db):
            add("knowledge", "knowledge_graph", "modules (communities), relationships of the targets",
                "architecture needs module structure", fallback=["codebase_memory"])
            add("knowledge", "metadata_storage", "persist / reuse graph symbols and relationships",
                "the next run reuses them instead of rebuilding", depends_on=["knowledge_graph"])
            add("knowledge", "graph_algorithms", "central files, cycles, coupling, dependents",
                "dependency metrics on the file graph", depends_on=["knowledge_graph"])
        elif T & {"investigate_architecture", "understand_dependencies"}:
            skipped["knowledge_graph"] = (f"{prof.file_count} files exceed graph_build_max_files="
                                          f"{cfg.graph_build_max_files}; codebase_memory covers relationships")
        else:
            skipped["knowledge_graph"] = "call relationships come from codebase_memory"
    else:
        skipped["knowledge_graph"] = skipped["codebase_memory"] = "the request needs no relationship analysis"

    # retrieval
    conceptual = "explain_behavior" in T or not has_symbols  # a named symbol is found by text and syntax
    if conceptual and task.search_queries and prof.embeddings_available and prof.file_count <= cfg.semantic_index_max_files:
        add("retrieval", "semantic_retrieval", "code chunks closest to the task's queries",
            "finds code by meaning when names are unknown", fallback=["code_search"])
    elif not conceptual:
        skipped["semantic_retrieval"] = "the request names its symbols; syntax and text search suffice"
    elif not prof.embeddings_available:
        skipped["semantic_retrieval"] = "no embeddings API key"
    else:
        skipped["semantic_retrieval"] = (f"{prof.file_count} files exceed semantic_index_max_files="
                                         f"{cfg.semantic_index_max_files}")
    add("retrieval", "code_search", "context around text hits", "always available; grounds every term",
        fallback=["repository_discovery"])
    if any(s.capability == "codebase_memory" for s in steps):
        add("retrieval", "codebase_memory", "source of traced callers/callees", "turns graph rows into code",
            depends_on=["codebase_memory"])
    if any(s.capability == "knowledge_graph" for s in steps):
        add("retrieval", "knowledge_graph", "neighbours of the targets as related code", "related implementations",
            depends_on=["knowledge_graph"])

    # validation
    add("validation", "evidence_validation", "verify paths, lines and snippets", "no unverified evidence is reported")
    add("validation", "code_search", "confirm symbols exist", "symbol claims are checked against the code")
    add("validation", "code_parsing", "confirm definitions are definitions", "kind and lines from the syntax tree")
    if persist:
        add("validation", "metadata_storage", "check files are current", "drop evidence from changed files")

    used = {s.capability for s in steps}
    for cap in _ALL:
        if cap not in used and cap not in skipped:
            skipped[cap] = "not needed for this request"
    engines = [e for e in ENGINE_ORDER if any(s.engine == e for s in steps)]
    return ExplorationPlan(steps=steps, engines=engines, skipped={k: v for k, v in skipped.items() if k not in used},
                           profile=prof)


def exploration_strategy(state: ScoutState) -> dict:
    run = NodeRun("exploration_strategy")
    prof = run.call("repository_discovery", profile, state["root"])
    if prof is None:  # fd missing or unreadable root: plan from defaults, discovery will report the error
        prof = RepoProfile(root=state["root"], file_count=0, is_git=in_git_repo(state["root"]))
    plan = plan_for(state["task"], prof, state["config"])
    caps = sorted({s.capability for s in plan.steps})
    return run.update(f"{len(plan.steps)} steps, engines {plan.engines}, {len(caps)} capabilities", plan=plan)
