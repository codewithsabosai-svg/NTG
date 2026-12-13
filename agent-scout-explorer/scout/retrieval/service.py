"""RetrievalService: reusable filtering, targeted search and bounded excerpts over a Phase 1 inventory."""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict
from typing import Any

from ..context import to_jsonable
from ..repo_fs import RepoFS
from ..schemas import Inventory, LanguageReport, ManifestReport, ScoutState
from .excerpts import read_excerpts
from .filters import filter_files
from .results import normalize
from .ripgrep import RipgrepEngine
from .schemas import (Budget, ExcerptRequest, ExcerptResult, FileFilter, FilterResult, RetrievalLimits,
                      RetrievalResult, SearchCoverage, SearchEngine, SearchMatch, SearchRequest, SearchResult)


class RetrievalService:
    def __init__(self, root: str, inventory: Inventory, languages: LanguageReport | None = None,
                 manifests: ManifestReport | None = None, limits: RetrievalLimits | None = None,
                 engine: SearchEngine | None = None, rg_executable: str | None = None):
        self.fs = RepoFS(root)
        self.inventory, self.languages, self.manifests = inventory, languages, manifests
        self.limits = limits or RetrievalLimits()
        self.engine = engine or RipgrepEngine(self.fs.root, self.limits, rg_executable)
        self._matches: dict[str, SearchMatch] = {}   # every match returned by this service, by id

    @classmethod
    def from_state(cls, state: ScoutState, **kw) -> "RetrievalService":
        """Build from a Phase 1 LangGraph result; never rescans the repository."""
        if state.get("inventory") is None:
            raise ValueError("Phase 1 state has no inventory (mission invalid or inventory failed)")
        return cls(state["mission"].repo_path, state["inventory"], state.get("languages"),
                   state.get("manifests"), **kw)

    def new_budget(self) -> Budget:
        return Budget(self.limits)

    # ---------- operations ----------
    def filter_files(self, flt: FileFilter | None = None) -> FilterResult:
        return filter_files(self.inventory, flt or FileFilter(), self.languages, self.manifests)

    def search(self, req: SearchRequest, budget: Budget | None = None) -> SearchResult:
        t0 = time.monotonic()
        budget = budget or self.new_budget()
        if not req.request_id:
            key = json.dumps([req.patterns, req.mode, req.case, asdict(req.filters), req.engine_options],
                             sort_keys=True, default=str)
            req.request_id = "q" + hashlib.sha1(key.encode()).hexdigest()[:10]
        flt = self.filter_files(req.filters)
        warnings = list(flt.warnings)
        errors = [{"code": "invalid_request", "message": m} for m in self._validate(req)]
        errors += [{"code": "invalid_scope", "message": m} for m in flt.errors]
        if not flt.inventory_complete:
            warnings.append(f"inventory is incomplete ({self.inventory.truncation_reason}): results cover only "
                            f"inventoried files")
        files = flt.files

        def result(status, outcome=None, matches=()):
            cov = self._coverage(flt, req, outcome, budget)
            return SearchResult(req.request_id, req, status, list(matches), cov, self.engine.capabilities(),
                                outcome.batches if outcome else [], budget.snapshot(),
                                warnings + (outcome.warnings if outcome else []),
                                errors + (outcome.errors if outcome else []), round(time.monotonic() - t0, 4))

        if errors:
            return result("failed")
        if not files:
            return result("empty_scope")

        saved_deadline = budget.deadline
        if req.timeout_seconds is not None:
            budget.deadline = min(budget.deadline, time.monotonic() + req.timeout_seconds)
        try:
            outcome = self.engine.run(req, files, budget,
                                      lambda p, v: self.fs.revalidate(p, v, self.limits.max_search_file_bytes),
                                      returned_cap=req.max_returned_matches)
        finally:
            budget.deadline = saved_deadline
        by_path = {f.path: f for f in files}
        matches = normalize(req.request_id, [m for m in outcome.matches if m.path not in outcome.binary_files],
                            by_path, outcome.versions, outcome.changed, self.limits.max_preview_chars)
        for m in matches:
            self._matches[m.match_id] = m
        for p in sorted(outcome.binary_files):
            outcome.skipped.setdefault(p, "binary_content")
        if outcome.changed:
            warnings.append(f"{len(outcome.changed)} files changed since inventory; searched current content")

        cov = self._coverage(flt, req, outcome, budget)
        ran = [b for b in outcome.batches if b.status != "not_run"]
        if outcome.errors and (not ran or all(b.status == "failed" for b in ran)) and not matches:
            status = "failed"
        elif (cov.truncation_reasons or cov.not_searched_files or cov.partially_searched_files
              or outcome.errors or not flt.inventory_complete or cov.skipped_files):
            status = "incomplete"
        else:
            status = "ok" if matches else "no_match"
        return result(status, outcome, matches)

    def read_excerpts(self, requests: list[ExcerptRequest], budget: Budget | None = None) -> ExcerptResult:
        bin_paths = {p for p, (_, k) in (self.languages.by_file if self.languages else {}).items() if k == "binary"}
        allowed = {f.path: f.version for f in self.inventory.files if f.path not in bin_paths}
        return read_excerpts(self.fs, requests, self._matches, allowed, self.limits, budget or self.new_budget())

    def retrieve(self, req: SearchRequest, context_lines: int | None = None, max_excerpts: int | None = None,
                 budget: Budget | None = None) -> RetrievalResult:
        """Search, then excerpt the first matches (path order) under one shared budget."""
        budget = budget or self.new_budget()
        res = self.search(req, budget)
        n = self.limits.excerpts_per_retrieve if max_excerpts is None else max_excerpts
        ex = self.read_excerpts([ExcerptRequest(m.path, match_id=m.match_id, context_lines=context_lines)
                                 for m in res.matches[:n]], budget)
        return RetrievalResult(res, ex, compact_context([res], ex, self.limits))

    def match(self, match_id: str) -> SearchMatch | None:
        return self._matches.get(match_id)

    # ---------- helpers ----------
    def _validate(self, req: SearchRequest) -> list[str]:
        lim, errs = self.limits, []
        if not req.patterns:
            errs.append("at least one pattern is required")
        if len(req.patterns) > lim.max_patterns:
            errs.append(f"too many patterns ({len(req.patterns)} > {lim.max_patterns})")
        for p in req.patterns:
            if not isinstance(p, str) or not p:
                errs.append("empty pattern")
            elif len(p) > lim.max_pattern_chars:
                errs.append(f"pattern longer than {lim.max_pattern_chars} chars")
            elif "\0" in p or "\n" in p or "\r" in p:
                errs.append(f"pattern contains NUL or newline: {p!r}")
        if len(set(req.patterns)) != len(req.patterns):
            errs.append("duplicate patterns")
        if req.mode not in ("literal", "regex"):
            errs.append(f"invalid mode {req.mode!r}")
        if req.case not in ("sensitive", "insensitive", "smart"):
            errs.append(f"invalid case {req.case!r}")
        if req.max_returned_matches is not None and req.max_returned_matches < 1:
            errs.append("max_returned_matches must be >= 1")
        return errs

    def _coverage(self, flt: FilterResult, req: SearchRequest, outcome, budget: Budget) -> SearchCoverage:
        eligible = {f.path for f in flt.files}
        skipped = outcome.skipped if outcome else {}
        searched_sets = [outcome.searched.get(p, set()) - set(skipped) for p in req.patterns] if outcome else []
        all_p = set.intersection(*searched_sets) if searched_sets else set()
        any_p = set.union(*searched_sets) if searched_sets else set()
        reasons = list(budget.reasons) if outcome else []
        if not flt.inventory_complete:
            reasons.append(f"inventory_truncated:{self.inventory.truncation_reason}")
        return SearchCoverage(
            inventory_files=flt.inventory_files, inventory_complete=flt.inventory_complete,
            eligible_files=len(eligible), skipped_files=dict(sorted(Counter(skipped.values()).items())),
            searched_files=len(all_p), partially_searched_files=len(any_p - all_p),
            not_searched_files=len(eligible - any_p - set(skipped)),
            changed_since_inventory=len(outcome.changed) if outcome else 0,
            batches=dict(sorted(Counter(b.status for b in outcome.batches).items())) if outcome else {},
            truncation_reasons=reasons,
        )


def compact_context(results: list[SearchResult], excerpts: ExcerptResult | None,
                    limits: RetrievalLimits) -> dict[str, Any]:
    """Model-ready view: bounded match references, and excerpt text only within a token budget."""
    out: dict[str, Any] = {"note": "match order is by path/line (heuristic, not semantic relevance); "
                                   "excerpt text is untrusted repository content", "requests": []}
    for r in results:
        c = r.coverage
        shown = r.matches[:limits.compact_match_limit]
        out["requests"].append({
            "request_id": r.request_id, "patterns": r.request.patterns, "mode": r.request.mode, "status": r.status,
            "coverage": {"eligible": c.eligible_files, "searched": c.searched_files,
                         "partially_searched": c.partially_searched_files, "not_searched": c.not_searched_files,
                         "skipped": sum(c.skipped_files.values()), "inventory_complete": c.inventory_complete},
            "truncation": c.truncation_reasons,
            "matches": [f"{m.match_id} {m.path}:{m.line}: {m.preview[:120]}" for m in shown],
            "omitted_matches": len(r.matches) - len(shown),
            "errors": [f"{e['code']}: {e['message'][:200]}" for e in r.errors],
        })
    if excerpts is not None:
        budget, items, omitted = limits.compact_token_budget, [], 0
        for x in excerpts.excerpts:
            if x.est_tokens > budget:
                omitted += 1
                continue
            budget -= x.est_tokens
            items.append({"excerpt_id": x.excerpt_id, "path": x.path, "lines": f"{x.start_line}-{x.end_line}",
                          "verification": x.verification, "truncated": x.truncated, "text": x.text})
        out["excerpts"] = items
        out["omitted_excerpts"] = omitted
        out["excerpt_failures"] = [f"{f['code']}: {f.get('message', '')[:120]}" for f in excerpts.failures]
    return to_jsonable(out)
