"""Node 8 - Structured Scout Report: validated evidence -> ScoutReport for downstream agents.

Everything structural is assembled in Python from validated data: files, symbols, relationships, architecture,
evidence, missing context and limitations. The model writes only the prose - summary, findings, execution
flow - and must cite evidence ids; findings citing no accepted evidence id are dropped, so nothing unsupported
enters the report. Without a model, findings are the validated evidence claims themselves.
"""
from __future__ import annotations

import json
from collections import defaultdict

from pydantic import BaseModel

import prompts
from llm import LLMUnavailable, structured
from nodes.common import NodeRun
from state import Finding, FlowStep, ScoutReport, ScoutState


class _Prose(BaseModel):
    summary: str
    findings: list[Finding]
    execution_flow: list[FlowStep]
    open_questions: list[str]


def _evidence_block(items) -> str:
    out = []
    for i in items:
        loc = f"{i.path}:{i.start_line}-{i.end_line}" if i.path and i.start_line else (i.path or "-")
        snippet = (i.snippet or "")[:1200]
        out.append(f"[{i.id}] {i.kind} {loc} (status {i.status}, confidence {i.confidence})\n"
                   f"claim: {i.claim}\n" + (f"```\n{snippet}\n```" if snippet else ""))
    return "\n\n".join(out)


def scout_report(state: ScoutState) -> dict:
    run = NodeRun("scout_report")
    task, cfg, plan = state["task"], state["config"], state.get("plan")
    disc, struct, know, val = state.get("discovery"), state.get("structural"), state.get("knowledge"), state.get("validated")
    items = val.items if val else []
    ids = {i.id for i in items}

    files: dict[str, dict] = defaultdict(lambda: {"why": [], "evidence_ids": []})
    for i in items:
        if i.path:
            files[i.path]["why"].append(i.claim)
            files[i.path]["evidence_ids"].append(i.id)
    relevant_files = [{"path": p, "why": v["why"][:4], "evidence_ids": v["evidence_ids"], "basis": "validated evidence"}
                      for p, v in sorted(files.items(), key=lambda kv: -len(kv[1]["evidence_ids"]))]
    for f in (disc.relevant_files if disc else [])[:10]:  # search-ranked candidates without verified evidence
        if f.path not in files:
            relevant_files.append({"path": f.path, "why": f.reasons[:3], "evidence_ids": [],
                                   "basis": "text search ranking (not validated)"})

    symbols = [{"name": i.symbol, "kind": i.claim.split(" ", 1)[0], "path": i.path, "lines": [i.start_line, i.end_line],
                "evidence_id": i.id} for i in items if i.kind == "definition"]
    relationships = [{"relationship": i.claim, "path": i.path, "line": i.start_line, "evidence_id": i.id,
                      "source": i.sources} for i in items if i.kind in ("reference", "relationship")]
    if struct and struct.call_chains:
        relationships += [{"call_chain": " -> ".join(c), "source": ["graph_algorithms"]} for c in struct.call_chains[:8]]
    architecture = {
        "languages": (disc.languages[:6] if disc else []),
        "frameworks": [{k: f[k] for k in ("name", "category", "language", "confidence")} for f in (disc.frameworks if disc else [])],
        "entry_points": disc.entry_points[:15] if disc else [],
        "directories": dict(list(disc.directories.items())[:15]) if disc else {},
        "modules": know.architecture[:8] if know else [],
        "metrics": {k: v for k, v in (know.metrics.items() if know else []) if k != "memory_overview"},
        "git": disc.git if disc and disc.git else None,
    }
    missing = [f"{n.reason}" + (f": {', '.join(n.targets)}" if n.targets else "") for n in (val.missing if val else [])]
    missing += [f"no definition found for symbol: {s}" for s, ok in (struct.resolved.items() if struct else []) if not ok]
    inv = state.get("investigation")
    for g in (val.gaps if val else []):  # still open after validation: stated, never guessed
        why = inv.unresolved.get(g.id) if inv else None
        if why and why.startswith("not_needed"):
            continue
        missing.append(f"not established: {g.kind} of {g.symbol} - "
                       + (why or f"not investigated within the budget; {g.reason}"))
    if val and val.rejected:
        missing.append(f"{len(val.rejected)} evidence items were rejected by validation (see exploration.rejected)")
    limitations = [f"{cap} not used: {why}" for cap, why in (plan.skipped.items() if plan else [])]
    limitations += list(state.get("warnings", []))[:30]
    limitations += [f"error: {e}" for e in state.get("errors", [])]
    if inv:
        limitations += [f"gap {gid} not investigated further: {why}" for gid, why in inv.unresolved.items()
                        if why.startswith("not_needed")]

    summary, findings, flow, written_by = "", [], [], "deterministic"
    if cfg.use_llm and items:
        context = json.dumps({"languages": [l["language"] for l in architecture["languages"]],
                              "frameworks": [f["name"] for f in architecture["frameworks"][:8]],
                              "entry_points": architecture["entry_points"][:8],
                              "call_chains": [r["call_chain"] for r in relationships if "call_chain" in r][:6],
                              "modules": [m.get("key_members") or m.get("module") for m in architecture["modules"][:6]],
                              "missing": missing[:8]}, default=str)
        try:
            prose = structured(_Prose, prompts.REPORT_SYSTEM, prompts.REPORT_USER.format(
                request=task.request, objective=task.objective, task_types=", ".join(task.task_types),
                context=context, evidence=_evidence_block(items)))
            kept = [Finding(statement=f.statement, evidence_ids=[e for e in f.evidence_ids if e in ids])
                    for f in prose.findings]
            dropped = [f.statement for f in kept if not f.evidence_ids]
            findings = [f for f in kept if f.evidence_ids]
            flow = [FlowStep(step=s.step, evidence_ids=[e for e in s.evidence_ids if e in ids])
                    for s in prose.execution_flow]
            flow = [s for s in flow if s.evidence_ids]
            summary, written_by = prose.summary, "llm"
            missing += [f"open question: {q}" for q in prose.open_questions[:6]]
            if dropped:
                limitations.append(f"{len(dropped)} model statements dropped for citing no validated evidence")
        except LLMUnavailable as e:
            run.warn(str(e))
        except Exception as e:  # noqa: BLE001
            run.warn(f"model call failed ({type(e).__name__}: {str(e)[:200]}); deterministic report")
    if written_by == "deterministic":
        targets = set(task.symbols)
        rank = {"definition": 0, "reference": 1, "relationship": 2, "framework": 3}
        merged: dict[str, list[str]] = {}
        for i in sorted((i for i in items if i.kind in rank),
                        key=lambda i: (not (i.symbol in targets), rank[i.kind], -(i.confidence or 0) * i.score)):
            statement = i.claim.split(" at ", 1)[0] if i.kind == "reference" else i.claim
            merged.setdefault(statement, []).append(i.id)  # the same claim at several lines: one finding
        findings = [Finding(statement=k, evidence_ids=v[:5]) for k, v in list(merged.items())[:20]]
        flow = []
        for chain in (struct.call_chains[:5] if struct else []):
            pairs = list(zip(chain, chain[1:]))
            cited = [i.id for i in items if i.kind in ("reference", "relationship")
                     and any(i.claim.startswith(f"{a} ") and b in i.claim for a, b in pairs)][:3]
            if cited:
                flow.append(FlowStep(step=" -> ".join(chain), evidence_ids=cited))
        defined = [s["name"] for s in symbols if s["name"] in targets] or [s["name"] for s in symbols]
        summary = (f"{len(items)} validated evidence items across {len(files)} files for: {task.objective}. "
                   + (f"Definitions: {', '.join(n for n in defined[:6] if n)}. " if defined else "")
                   + (f"Not established: {'; '.join(missing[:3])}." if missing else "All checks of the task are covered."))

    report = ScoutReport(
        request=task.request, objective=task.objective, task_types=list(task.task_types), summary=summary,
        findings=findings, execution_flow=flow, relevant_files=relevant_files[:25], symbols=symbols,
        relationships=relationships[:40], architecture=architecture, evidence=items, missing_context=missing,
        limitations=limitations,
        exploration={"history": list(state.get("history", [])), "capabilities_used": sorted(set(state.get("capabilities_used", []))),
                     "validation_cycles": state.get("cycles", 0), "revisits": state.get("retries", {}),
                     "coverage": val.coverage if val else {}, "rejected": (val.rejected[:30] if val else []),
                     "task_source": task.source,
                     "investigation": ({"rounds": state.get("investigations", 0), "tool_calls": inv.tool_calls,
                                        "steps": inv.steps, "established": inv.resolved, "unresolved": inv.unresolved}
                                       if inv else None),
                     "plan": [f"{s.engine}:{s.capability} - {s.operation}" for s in (plan.steps if plan else [])]},
        written_by=written_by)
    return run.update(f"{len(findings)} findings, {len(items)} evidence items ({written_by})", report=report)
