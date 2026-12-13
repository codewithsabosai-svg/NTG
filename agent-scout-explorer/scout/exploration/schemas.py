"""Sprint 4 contracts: mission budgets, LLM output models (Pydantic), evidence and the mission report."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

QuestionStatus = Literal["open", "answered", "unanswerable"]


@dataclass
class ExplorationBudget:
    """Mission-level limits, enforced deterministically by Python (never by the model)."""
    max_iterations: int = 12               # decide -> act -> observe cycles
    max_tool_calls: int = 20
    max_model_calls: int = 20              # interpret + plan + decisions + final report
    max_tokens: int = 120_000              # prompt + completion, provider-reported (estimated when absent)
    max_seconds: float = 300.0             # whole mission wall clock; every operation gets the remaining time
    max_no_progress: int = 3               # consecutive iterations without new evidence or answered questions
    max_model_failures: int = 3            # consecutive unusable model replies before giving up
    max_completion_tokens: int = 1_500     # per model call
    model_timeout_seconds: float = 60.0    # per model call, clamped to the mission deadline
    index_max_files: int = 5_000           # structural index over the mission scope
    index_timeout_seconds: float = 60.0
    max_questions: int = 8
    max_evidence: int = 200
    context_evidence_tokens: int = 4_000   # evidence text shown to the model per decision
    history_window: int = 6                # recent actions shown in full to the model
    max_tool_result_items: int = 30        # items per tool result shown to the model


# ---------- LLM outputs (validated; anything else is a model failure) ----------

class QuestionSpec(BaseModel):
    text: str = Field(min_length=3, max_length=400)
    required: bool = True
    priority: int = Field(default=2, ge=1, le=3)  # 1 = highest


class Interpretation(BaseModel):
    objective_summary: str = Field(max_length=600)
    questions: list[QuestionSpec] = Field(min_length=1)
    success_criteria: list[str] = Field(default_factory=list)


class ScopeSpec(BaseModel):
    directories: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not (self.directories or self.languages or self.include or self.exclude)


class Plan(BaseModel):
    strategy: str = Field(max_length=1_500)
    scope: ScopeSpec = Field(default_factory=ScopeSpec)
    question_order: list[str] = Field(default_factory=list)   # question ids, highest priority first


class ToolCall(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    rationale: str = Field(default="", max_length=600)


class QuestionUpdate(BaseModel):
    question_id: str
    status: QuestionStatus
    answer: str = Field(default="", max_length=1_200)
    evidence_ids: list[str] = Field(default_factory=list)


class Decision(BaseModel):
    analysis: str = Field(default="", max_length=1_500)        # gaps and what was learned
    question_updates: list[QuestionUpdate] = Field(default_factory=list)
    new_questions: list[QuestionSpec] = Field(default_factory=list)
    scope_update: ScopeSpec | None = None
    action: ToolCall | None = None
    complete: bool = False

    @field_validator("action", mode="before")
    @classmethod
    def _empty_action(cls, v):
        return None if v in ({}, "", "none", "null") else v


FindingCategory = Literal["security", "dependencies", "performance", "configuration", "architecture", "history", "code"]


class Finding(BaseModel):
    statement: str = Field(min_length=3, max_length=1_200)
    evidence_ids: list[str] = Field(default_factory=list)   # none = an inference; reported as unverified
    confidence: Literal["high", "medium", "low"] = "medium"
    category: FindingCategory | None = None


class FinalReport(BaseModel):
    summary: str = Field(max_length=3_000)
    findings: list[Finding] = Field(default_factory=list)


# ---------- runtime records ----------

@dataclass
class Question:
    question_id: str
    text: str
    required: bool
    priority: int
    status: QuestionStatus = "open"
    answer: str = ""
    evidence_ids: list[str] = field(default_factory=list)
    origin: str = "interpretation"       # interpretation | replan | fallback


@dataclass
class EvidenceItem:
    evidence_id: str                     # stable hash of (kind, path, lines, key)
    kind: str                            # file | text_match | excerpt | symbol | outline | reference | dependency | call
    path: str
    start_line: int | None
    end_line: int | None
    content: str                         # bounded, secret-redacted text shown to the model
    verification: str                    # Phase 2 excerpt verification, "matched" (search), "parsed" (Tree-sitter), "inventory"
    confidence: str                      # Phase 2/3 semantics: same_file | import_linked | ... | verified | heuristic
    provenance: dict[str, Any]           # {tool, call_id, iteration, + match_id / excerpt_id / symbol_id / request_id}
    redacted: bool = False
    location: str = ""                   # lines | file | directory | unread | repository | invalid (set on collect)
    source_hash: str | None = None       # sha1 of the cited lines (or file) when collected; re-checked at report time


@dataclass
class ToolOutcome:
    status: Literal["ok", "empty", "partial", "failed", "rejected"]
    summary: dict[str, Any]              # bounded, model-facing
    evidence: list[EvidenceItem] = field(default_factory=list)
    error: str | None = None
    limitations: list[str] = field(default_factory=list)


@dataclass
class ActionRecord:
    iteration: int
    call_id: str
    tool: str
    args: dict[str, Any]
    rationale: str
    status: str                          # ok | empty | partial | failed | rejected | duplicate | invalid
    new_evidence: int
    detail: str = ""
    elapsed_seconds: float = 0.0
