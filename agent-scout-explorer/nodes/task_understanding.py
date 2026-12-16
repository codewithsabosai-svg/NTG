"""Node 1 - Task Understanding & Exploration: request -> TaskContext.

The model interprets the request (objective, task types, symbols, keywords, queries, scope) against a short
outline of the repository. Python then checks what it can: scope folders and file hints must exist, and
identifiers written in the request are always kept. Without a model, a deterministic reading of the request
is used (identifiers, paths, cue words) and a warning says so.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path, PurePosixPath

from pydantic import BaseModel

import prompts
from code_parsing import detect_language
from code_search import search as text_search
from llm import LLMUnavailable, structured
from nodes.common import NodeRun
from repository_discovery import VENDORED_DIRS, discover
from state import ScoutState, TaskContext, TaskType


class _Draft(BaseModel):
    objective: str
    task_types: list[TaskType]
    requirements: list[str]
    constraints: list[str]
    expected_outcome: str
    keywords: list[str]
    symbols: list[str]
    file_hints: list[str]
    technologies: list[str]
    entry_points: list[str]
    search_queries: list[str]
    scope: list[str]


# identifiers as developers write them: camelCase, PascalCase, snake_case, dotted, or `quoted`
_IDENT = re.compile(r"`([^`\n]{2,80})`|\b([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)+|[a-z_$]+[A-Z][\w$]*|"
                    r"[A-Z][a-z0-9]+[A-Z][\w$]*|[a-z][a-z0-9]*_[\w$]+|__\w+__)\b")
_PATH = re.compile(r"(?<![\w/.-])((?:[\w.@-]+/)+[\w.@*-]+|[\w-]+\.[A-Za-z][\w]{0,8})(?![\w/])")
# shortcut: the no-model fallback reads English cue words only; the model path handles other languages.
_CUES: dict[str, tuple[str, ...]] = {
    "trace_execution": ("trace", "flow", "call chain", "calls", "invoked", "executed", "execution", "what happens"),
    "understand_dependencies": ("depend", "uses", "used by", "imports", "impact", "affected", "coupl"),
    "investigate_architecture": ("architecture", "structure", "module", "layer", "overview", "framework", "organized"),
    "investigate_history": ("history", "changed", "commit", "recent", "who wrote", "blame", "regression", "when did"),
    "identify_symbols": ("class", "function", "method", "symbol", "defined", "definition", "interface"),
    "explain_behavior": ("how does", "how is", "explain", "why does", "behaviour", "behavior", "works"),
    "locate_code": ("where", "find", "locate", "which file", "implemented", "handled"),
}
_DATA_EXT = {"md", "json", "yml", "yaml", "toml", "txt", "html", "css", "xml", "ini", "cfg", "lock", "env", "sql", "csv"}
_STOP = set("""a an the and or of to in on for with without by from at as is are was were be been being this that
these those it its into how what where which who why when does do did can could should would will shall may might
must i we you they me my our your their please find show tell explain locate code file files function functions
class classes method methods repository repo project implement implemented implementation work works using use
used all any some about there here then than also just only need want get make let trace traces flow
call calls called caller callers check checks happen happens handle handles who whom""".split())


def outline(root: str, max_dirs: int = 60) -> str:
    """Top two folder levels with file counts: enough for the model to choose a scope."""
    files = discover(root, kind="file", exclude=VENDORED_DIRS, hidden=True)
    counts = Counter("/".join(f.split("/")[:2]) if f.count("/") >= 2 else (f.split("/")[0] + "/" if "/" in f else ".")
                     for f in files)
    rows = [f"{d}  ({n} files)" for d, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:max_dirs]]
    return f"{len(files)} files\n" + "\n".join(rows)


def _is_file_name(s: str) -> bool:
    """session.ts is a file, EvidenceValidator.validate a symbol: the suffix is a parsable or data extension."""
    suffix = s.rsplit(".", 1)[-1] if "." in s else ""
    return bool(suffix) and (detect_language(s) is not None or suffix.lower() in _DATA_EXT)


def heuristic(request: str) -> TaskContext:
    """Deterministic reading of the request, used without a model."""
    low = request.lower()
    types = [t for t, cues in _CUES.items() if any(c in low for c in cues)] or ["locate_code"]
    symbols = []
    for m in _IDENT.finditer(request):
        s = (m.group(1) or m.group(2)).strip()
        if s and "/" not in s and s.lower() not in _STOP and not _is_file_name(s):
            symbols.append(s)
    paths = [m.group(1) for m in _PATH.finditer(request) if "/" in m.group(1) or "." in m.group(1)]
    words = [w for w in re.findall(r"[A-Za-z_][\w-]{2,}", request) if w.lower() not in _STOP]
    keywords = list(dict.fromkeys(symbols + [w for w in words if w not in symbols]))[:10]
    return TaskContext(request=request, objective=request.strip().split("\n")[0][:300], task_types=types,
                       keywords=keywords, symbols=list(dict.fromkeys(symbols))[:10], file_hints=paths,
                       search_queries=[request.strip()[:300]], source="heuristic")


def _occurs(run: NodeRun, root: str, name: str) -> bool:
    res = run.call("code_search", text_search, root, name, literal=True, word=True, case="sensitive", max_results=1)
    return res is None or bool(res.matches)  # search unavailable: keep the symbol


def _verify(task: TaskContext, root: str, run: NodeRun) -> TaskContext:
    """Keep what the repository confirms: existing scope folders and file hints; request identifiers stay."""
    r = Path(root)
    task.scope = [s.strip("/").replace("\\", "/") for s in task.scope
                  if s.strip("/") and (r / s.strip("/")).is_dir()]
    hints = []
    for h in task.file_hints:
        h = h.replace("\\", "/").strip("/")
        if (r / h).exists():
            hints.append(h)
        elif "/" not in h:  # a bare file name: resolve it in the repository
            hints += run.call("repository_discovery", discover, root, f"^{re.escape(h)}$", kind="file",
                              exclude=VENDORED_DIRS, max_results=5) or []
    task.file_hints = list(dict.fromkeys(hints))
    for s in heuristic(task.request).symbols:  # identifiers the user typed are never dropped
        if s not in task.symbols:
            task.symbols.append(s)
    named_files = {PurePosixPath(h).name for h in task.file_hints}
    task.symbols = [s for s in task.symbols if s not in named_files and s not in task.file_hints]
    task.symbols = [s for s in dict.fromkeys(x.strip("`() ") for x in task.symbols) if s]
    # a plain word ("provider") is a concept, not a symbol, unless the request writes it as code
    concepts = [s for s in task.symbols if re.fullmatch(r"[a-z]+", s)
                and not re.search(rf"`{s}`|\b{s}\(", task.request)]
    task.keywords = concepts + [k for k in task.keywords if k not in concepts]
    task.symbols = [s for s in task.symbols if s not in concepts][:15]
    if task.source == "llm":
        typed = set(heuristic(task.request).symbols)
        absent = [s for s in task.symbols if s not in typed and not _occurs(run, root, s.rpartition(".")[2])]
        if absent:
            run.warn(f"model-proposed symbols not in the repository, kept as keywords: {absent}")
            task.symbols = [s for s in task.symbols if s not in absent]
            task.keywords = [k for k in task.keywords if k not in absent]
    task.keywords = [k for k in dict.fromkeys(k.strip() for k in task.keywords) if k][:12]
    return task


def task_understanding(state: ScoutState) -> dict:
    run = NodeRun("task_understanding")
    request, root, cfg = state["request"], state["root"], state["config"]
    task = None
    if cfg.use_llm:
        repo_outline = run.call("repository_discovery", outline, root) or "(outline unavailable)"
        try:
            d = structured(_Draft, prompts.TASK_UNDERSTANDING_SYSTEM,
                           prompts.TASK_UNDERSTANDING_USER.format(request=request, outline=repo_outline))
            task = TaskContext(request=request, source="llm", **d.model_dump())
        except LLMUnavailable as e:
            run.warn(f"{e}; using the deterministic reading of the request")
        except Exception as e:  # noqa: BLE001 - provider or parsing failure
            run.warn(f"model call failed ({type(e).__name__}: {str(e)[:200]}); using the deterministic reading")
    if task is None:
        task = heuristic(request)
    task = _verify(task, root, run)
    note = f"{task.source}: {', '.join(task.task_types)}; symbols {task.symbols[:5]}; scope {task.scope or 'repo'}"
    return run.update(note, task=task)
