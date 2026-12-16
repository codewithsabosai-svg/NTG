"""Node 7 - Evidence Collector & Validator: only evidence the repository confirms reaches the report.

Collects evidence from every engine (retrieved code, framework detections, commits, relationships), then:
- evidence_validation: path inside the repository, lines exist, snippet at those lines (relocated
  snippets get their real lines; unsupported ones are rejected);
- code_parsing: a "definition" must be a definition of that name in the syntax tree;
- code_search: a symbol not in its snippet must at least exist in the repository;
- metadata_storage: evidence from files changed since discovery scanned them is stale and rejected.
Duplicates and evidence unrelated to the task are dropped. Coverage of the task's needs is checked; gaps
become Needs that the graph routes back to the responsible engine, and specific Gaps (a missing definition,
callers, an execution path, or the body of a function that validated code calls) for the gap investigator.
Evidence found by the investigator goes through exactly the same checks.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from code_parsing import parse_file
from code_search import search as text_search
from evidence_validation import EvidenceValidator
from metadata_storage import MetadataStore
from nodes.common import NodeRun, called_names, extract_structure, imported_names, is_test_path, read_lines, terms_score
from state import EvidenceItem, Gap, Need, ScoutState, ValidatedEvidence

ACCEPT = {"verified": 1.0, "relocated": 0.85, "approximate": 0.6}


def _hid(prefix: str, *parts) -> str:
    """Stable evidence id (the built-in hash() changes between processes)."""
    return prefix + hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8]


def _collect(state: ScoutState) -> list[EvidenceItem]:
    items = list(state["retrieval"].items) if state.get("retrieval") else []
    if state.get("investigation"):
        items += state["investigation"].items
    disc, struct, know = state.get("discovery"), state.get("structural"), state.get("knowledge")
    have = {(i.path, i.start_line) for i in items}
    if disc:
        for fw in disc.frameworks[:10]:
            ev = next((e for e in fw["evidence"] if e.get("path")), None)
            if ev:
                path, _, line = ev["path"].partition(":")
                line = int(line) if line.isdigit() else None
                items.append(EvidenceItem(
                    id=_hid("F", fw["name"]), kind="framework", path=path, start_line=line, end_line=line,
                    claim=f"{fw['name']} ({fw['category']}, {fw['language']}) detected with confidence "
                          f"{fw['confidence']}: {ev['kind']} {ev['detail']}", sources=["framework_detection"],
                    score=0.5 + fw["confidence"] / 2))
        for c in disc.recent_commits[:10]:
            items.append(EvidenceItem(id=f"H{c['short']}", kind="history", claim=f"{c['short']} {c['date'][:10]} "
                                      f"{c['author']}: {c['summary']} (files: {', '.join(c['files'][:5])})",
                                      sources=["git_intelligence"], score=0.5))
    rels = (struct.references if struct else []) + (know.relationships if know else [])
    for r in rels:
        if r.path and r.line and (r.path, r.line) not in have:
            items.append(EvidenceItem(id=_hid("R", r.src, r.dst, r.path, r.line),
                                      kind="relationship", claim=f"{r.src} {r.kind} {r.dst}", path=r.path,
                                      start_line=r.line, end_line=r.line, symbol=r.dst.rpartition(".")[2].rstrip("()"),
                                      sources=[r.source], score=0.45))
        elif not r.line and r.kind in ("calls", "depends_on", "imports", "inherits", "imports_from"):
            items.append(EvidenceItem(id=_hid("R", r.src, r.dst, r.kind), kind="relationship",
                                      claim=f"{r.src} {r.kind} {r.dst}", path=r.path, sources=[r.source], score=0.4))
    return items


def _hash(root: str, rel: str) -> str | None:
    try:
        return hashlib.sha1((Path(root) / rel).read_bytes()).hexdigest()
    except OSError:
        return None


def evidence_validator(state: ScoutState) -> dict:
    run = NodeRun("evidence_validator")
    root, task, plan, cfg = state["root"], state["task"], state["plan"], state["config"]
    struct, know, disc = state.get("structural"), state.get("knowledge"), state.get("discovery")
    validator = run.call("evidence_validation", EvidenceValidator, root)
    terms = list(dict.fromkeys(task.symbols + task.keywords))
    targets = task.symbols[:cfg.max_target_symbols]
    accepted: list[EvidenceItem] = []
    rejected: list[dict] = []
    defs_cache: dict[str, list] = {}
    exists_cache: dict[str, bool] = {}

    stored_hash: dict[str, str] = {}
    if plan.uses("validation", "metadata_storage"):
        store = run.call("metadata_storage", MetadataStore, root)
        if store:
            try:
                stored_hash = {f["path"]: f["hash"] for f in store.files()}
            finally:
                store.close()

    def reject(it: EvidenceItem, reason: str):
        rejected.append({"id": it.id, "kind": it.kind, "path": it.path, "claim": it.claim[:160], "reason": reason})

    def symbol_exists(name: str) -> bool:
        if name not in exists_cache:
            res = run.call("code_search", text_search, root, name, literal=True, word=True, case="sensitive",
                           max_results=1)
            exists_cache[name] = bool(res and res.matches)
        return exists_cache[name]

    seen: set = set()
    for it in sorted(_collect(state), key=lambda i: -i.score):
        key = (it.kind, it.path, it.start_line, it.claim if it.kind in ("history", "relationship") else "")
        if key in seen or it.id in {a.id for a in accepted}:
            continue
        seen.add(key)
        if it.kind == "history":  # straight from the repository's git history
            it.status, it.confidence = "verified", 1.0
            accepted.append(it)
            continue
        if it.kind == "relationship" and not it.path:
            # no location: both ends must exist as names in the code
            src, dst = it.claim.split(" ", 1)[0], it.claim.rsplit(" ", 1)[-1]
            names = [n.rpartition(".")[2].rstrip("()") for n in (src, dst)]
            if all(("/" in n or symbol_exists(n)) for n in names):
                it.status, it.confidence = "verified", 0.6
                accepted.append(it)
            else:
                reject(it, "an end of the relationship does not exist in the code")
            continue
        if it.path and stored_hash.get(it.path) and _hash(root, it.path) != stored_hash[it.path]:
            reject(it, "stale: the file changed after discovery scanned it")
            continue
        if validator is None:
            reject(it, "evidence_validation unavailable")
            continue
        v = run.call("evidence_validation", validator.validate,
                     {"path": it.path, "start_line": it.start_line, "end_line": it.end_line,
                      "snippet": it.snippet or "", "symbol": _short(it.symbol) or None})
        if v is None or v.status not in ACCEPT:
            reject(it, f"{v.status}: {v.reason}" if v else "validation failed")
            continue
        if v.actual and (v.actual[0], v.actual[1]) != (it.start_line, it.end_line) and it.start_line:
            it.start_line, it.end_line = v.actual
        conf = v.confidence
        if it.symbol and v.symbol_found is False:
            if not symbol_exists(it.symbol.rpartition(".")[2]):
                reject(it, f"symbol {it.symbol} does not exist in the repository")
                continue
            conf *= 0.7
        if it.kind == "definition" and it.symbol:
            if it.path not in defs_cache:
                parsed = run.call("code_parsing", parse_file, Path(root) / it.path)
                defs_cache[it.path] = extract_structure(parsed, it.path)[0] if parsed else []
            name = it.symbol.rpartition(".")[2]
            if defs_cache[it.path] and not any(d.name == name and d.start_line == it.start_line
                                               for d in defs_cache[it.path]):
                reject(it, f"no definition of {name} at {it.path}:{it.start_line} in the syntax tree")
                continue
        relevant = (it.kind in ("definition", "reference", "framework") or it.score >= 0.6
                    or terms_score(f"{it.path}\n{it.snippet or ''}\n{it.claim}", terms) > 0)
        if not relevant:
            reject(it, "not related to the task's terms")
            continue
        it.status, it.confidence = v.status, round(conf, 3)
        accepted.append(it)

    ranked = sorted(accepted, key=lambda i: (-(i.confidence or 0) * i.score))
    reserved = [i for i in ranked if i.kind == "history"][:3] + [i for i in ranked if i.kind == "framework"][:2]
    rest = [i for i in ranked if i not in reserved][:max(0, cfg.max_evidence - len(reserved))]
    accepted = sorted(reserved + rest, key=lambda i: (-(i.confidence or 0) * i.score))
    T = set(task.task_types)
    coverage: dict[str, bool] = {"relevant code located": any(i.kind in ("code", "definition", "reference")
                                                              for i in accepted)}
    for t in targets:
        coverage[f"definition of {t}"] = any(i.kind == "definition" and i.symbol and
                                             (i.symbol == t or i.symbol.endswith("." + t)) for i in accepted)
    if T & {"trace_execution", "understand_dependencies"} and targets:
        coverage["relationships of the targets"] = any(i.kind in ("reference", "relationship") for i in accepted)
    if "investigate_architecture" in T:
        coverage["architecture overview"] = bool(disc and disc.languages and (disc.frameworks or (know and know.architecture)
                                                                           or disc.directories))
    if "investigate_history" in T:
        coverage["change history"] = any(i.kind == "history" for i in accepted)

    missing: list[Need] = []
    undefined = [t for t in targets if not coverage.get(f"definition of {t}", True)]
    if undefined:
        missing.append(Need(engine="structural", reason="definitions not verified", targets=undefined))
    if not coverage.get("relationships of the targets", True):
        missing.append(Need(engine="knowledge" if "knowledge" in plan.engines else "structural",
                            reason="no verified relationships for the targets", targets=targets))
    if not coverage["relevant code located"]:
        missing.append(Need(engine="retrieval" if task.search_queries else "discovery",
                            reason="no verified code for the task", targets=task.keywords[:5]))
    if not coverage.get("architecture overview", True):
        missing.append(Need(engine="knowledge" if "knowledge" in plan.engines else "discovery",
                            reason="architecture not established", targets=[]))
    if not coverage.get("change history", True):
        missing.append(Need(engine="discovery", reason="no history found", targets=task.keywords[:3]))

    gaps = _gaps(state, accepted, coverage)
    for g in gaps:
        coverage.setdefault(f"{g.kind} of {g.symbol}", False)
    result = ValidatedEvidence(items=accepted, rejected=rejected, coverage=coverage,
                               sufficient=all(coverage.values()), missing=missing, gaps=gaps)
    return run.update(f"{len(accepted)} accepted, {len(rejected)} rejected; coverage "
                      f"{sum(coverage.values())}/{len(coverage)}; gaps {[g.id for g in gaps]}", validated=result)


def _stems(text: str) -> set[str]:
    """4-letter stems of the words of a text (routing, route -> rout)."""
    return {w[:4] for w in _words(text) if len(w) >= 4}


def _words(name: str) -> list[str]:
    """camelCase / snake_case / prose -> lower-case words."""
    return [w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", name or "")]


def _stem_share(text: str, stems: set[str]) -> float:
    """Share of the task's word stems that a piece of code also uses (identifiers and comments)."""
    return len(stems & _stems(text)) / len(stems) if stems else 0.0


def _relevance(name: str, stems: set[str]) -> float:
    """Share of the words of an identifier that the task also uses."""
    words = [w for w in _words(name) if len(w) >= 4]
    return sum(w[:4] in stems for w in words) / len(words) if words else 0.0


def _short(symbol: str | None) -> str:
    return (symbol or "").rpartition(".")[2].rstrip("()")


def _gaps(state: ScoutState, accepted: list[EvidenceItem], coverage: dict[str, bool]) -> list[Gap]:
    """Specific missing evidence, most important first:
    - definition: a target symbol without a verified definition;
    - execution_path / callers: a target (trace / dependency task) without verified callers;
    - callee / dependency: a function that validated code calls, which this repository defines (callee) or
      imports (dependency), whose definition is not in the evidence.
    Callees are taken from the pipeline's evidence only, so investigator findings close gaps but never open
    new ones (the investigation cannot widen without bound)."""
    task, cfg, struct = state["task"], state["config"], state.get("structural")
    T = set(task.task_types)
    targets = task.symbols[:cfg.max_target_symbols]
    defined = {_short(i.symbol) for i in accepted if i.kind == "definition"}
    called = {_short(i.symbol) for i in accepted if i.kind in ("reference", "relationship")}
    gaps: list[Gap] = []
    for t in targets:
        if not coverage.get(f"definition of {t}", True):
            gaps.append(Gap(id=f"definition:{t}", kind="definition", symbol=t,
                            reason=f"{t} is named by the task but no verified definition was found"))
        elif T & {"trace_execution", "understand_dependencies"} and _short(t) not in called:
            kind = "execution_path" if "trace_execution" in T else "callers"
            gaps.append(Gap(id=f"{kind}:{t}", kind=kind, symbol=t,
                            reason=f"no verified code path reaching {t}" if kind == "execution_path"
                            else f"no verified callers or dependents of {t}"))

    repo_defs = {}
    for d in (struct.definitions if struct else []):
        if not is_test_path(d.path):
            repo_defs.setdefault(d.name, d)
    investigated = {i.id for i in state["investigation"].items} if state.get("investigation") else set()
    weight: dict[str, float] = {}
    raised: dict[str, list[str]] = {}
    imported: dict[str, bool] = {}
    call_line: dict[str, str] = {}
    core = [i for i in accepted if i.kind in ("definition", "code", "reference") and i.path and i.snippet
            and i.id not in investigated and not is_test_path(i.path)]
    stems = _stems(" ".join([task.request] + task.keywords + task.symbols))
    per_file: dict[str, int] = {}
    for i in core:
        per_file[i.path] = per_file.get(i.path, 0) + 1
    densest = max(per_file.values(), default=1)
    target_names = {_short(t) for t in targets}
    for i in core:
        file_imports = imported_names(read_lines(state["root"], i.path))
        own = _short(i.symbol)
        # a call made by code that is itself about the task (routeRequest for "request routing") is on the
        # path the task asks about; a call made by an incidental helper mostly is not
        caller_relevance = 2.0 if own in target_names else max(
            _relevance(own, stems), _stem_share(i.snippet, stems))  # unnamed chunks: judged by their text
        for name in called_names(i.snippet):
            if name == own or name in defined or len(name) < 3:
                continue
            if name in repo_defs or name in file_imports:
                weight[name] = weight.get(name, 0.0) + (i.score or 0.5) * (1 + 3 * caller_relevance) \
                    + _relevance(name, stems)
                raised.setdefault(name, []).append(i.id)
                if name not in call_line:
                    at = next((n for n, l in enumerate(i.snippet.splitlines()) if name in l), 0)
                    call_line[name] = f"{i.path}:{(i.start_line or 1) + at}: `{i.snippet.splitlines()[at].strip()[:140]}`"
                imported[name] = name not in repo_defs
    for name, d in repo_defs.items():  # defined where the validated evidence concentrates: likely core logic
        if name in weight:
            weight[name] += 3 * per_file.get(d.path, 0) / densest
    for name in weight:
        if imported[name]:  # imported, definition location unknown: often infrastructure (db, logging)
            weight[name] *= 0.5
    for name in sorted(weight, key=lambda n: -weight[n]):
        d = repo_defs.get(name)
        kind = "dependency" if imported[name] else "callee"
        gaps.append(Gap(id=f"{kind}:{name}", kind=kind, symbol=name, hint_path=d.path if d else None,
                        raised_by=raised[name][:3],
                        reason=f"{'implementation' if d else 'definition (imported)'} missing; called at {call_line[name]}"
                               f" (evidence {', '.join(raised[name][:3])})"))
    return gaps[:cfg.max_gaps]
