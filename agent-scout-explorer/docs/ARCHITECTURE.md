# Scout architecture

Scout is a read-only repository investigator. Each layer reuses the layer below it and never rescans the repository.

```
Phase 1  scout/graph.py           LangGraph: mission -> inventory -> (directories || languages || manifests) -> context
Phase 2  scout/retrieval/         RetrievalService: scoped filtering, ripgrep search, verified excerpts, budgets
Phase 3  scout/structure/         CodeIndex: Tree-sitter symbols/imports/calls, dependency edges, references
Sprint 4 scout/exploration/       LangGraph: interpret -> plan -> [decide -> execute -> collect]* -> finalize
```

**Shared invariants**
- **Read-only.** All file access goes through `RepoFS`. Before every read it rechecks symlinks, junctions, the repository boundary and file metadata.
- **One inventory.** The Phase 1 `Inventory` is the single source of truth. Sensitive files (`.env*`, keys, credentials) are never inventoried, so no later layer can reach them.
- **Evidence.** Every result carries provenance:
  - Phase 1: `Evidence`, including the detection method.
  - Phase 2: `RetrievalEvidence`, with request id, line, byte offset and file version, plus a verification status.
  - Phase 3: syntactic locations and link confidence.
- **Bounded output.** Each layer offers a compact, size-capped view meant for model context.

## Phase 1–3 (deterministic)

**Phase 1** (see the README's language-detection section):
- **Languages** are detected in layers, from Pygments patterns through `analyse_text` content scoring, Magika, the shebang and repository context. There are no hand-written language tables.
- **Manifests** are parsed into ecosystems and project roots.

**Phase 2:**
- `RetrievalService` converts a `FileFilter` into an explicit file list and runs ripgrep with `--no-config --no-ignore --no-follow`.
- Matches are committed in path order, and cumulative `Budget`s apply.
- `read_excerpts` verifies each excerpt against the match: version, sha1 of the line, and offsets.

**Phase 3:**
- `CodeIndex` discovers grammars at runtime from installed `tree-sitter-*` packages and `tree-sitter-language-pack`.
- One engine: queries are synthesized from each grammar's node kinds and the shared naming vocabulary (`conventions.py`), plus the grammar's `tags.scm`. Fields are read in Python. There are no per-language rules, and one generic resolver handles imports (file or directory targets; no stdlib kind).
- It is incremental: unchanged files, by version or content hash, are reused.
- `find_references` runs a Phase 2 search, then filters syntactically (comments, strings, self-definitions). It accepts a `filters` scope.

## Sprint 4: autonomous exploration

### Division of labour

| The LLM decides | Python enforces |
|---|---|
| Investigation questions and success criteria | Pydantic validation of every reply (one repair retry) |
| Strategy, scope and question priority | Scope validity: inside the repository, matches inventoried files |
| The next tool and its arguments, or completion | Tool existence, availability, argument schema, duplicates |
| Which evidence answers which question | Cited evidence ids must exist; completion requires every required question resolved |
| Final summary and findings | Findings without valid evidence are dropped and reported |
| | Budgets, deadlines, redaction, termination |

### Workflow (`graph.py`)

```
START -> interpret_mission -> plan_exploration -> decide_next_action --(action ok)--> execute_tool -> collect_evidence
                                                       ^      |   \--(invalid/duplicate/no action: feedback)--> (itself)
                                                       |      \--(stop condition)--> finalize_exploration -> END
                                                       \-------------------------------------------/
```

- **interpret_mission.** Turns the mission into questions (`q1..qn`, required flag, priority) and success criteria. If the model fails, the objective itself becomes the one required question.
- **plan_exploration.** Produces a strategy, an optional `ScopeSpec` and a question order. The scope is validated by `Session.set_scope`; an invalid or empty scope is refused with a warning and the whole repository is used.
- **decide_next_action.**
  1. Deterministic stop checks, in order: time, iterations, tool calls, consecutive model failures, no progress, repeated internal errors, no available tools.
  2. One model call with bounded context: questions, scope, remaining budget, tool definitions, the last `history_window` actions, the last observation (≤ 6,000 chars), an evidence catalog (newest first, ≤ `context_evidence_tokens`) and validation feedback.
  3. Question updates are validated against the evidence store. The model may also add questions or refine the scope.
  4. If it proposes completion, that is accepted only when no required question is still open.
  5. The proposed action is validated and checked for duplicates (canonical tool + arguments).
- **execute_tool.** Rechecks the tool and time budgets, then runs the handler. A `ToolError` is an expected, model-facing failure. Any other exception counts as an internal error; three of them end the mission (`unrecoverable_failure`).
- **collect_evidence.** Deduplicates evidence by a stable id (kind, path, lines, key), caps the store at `max_evidence`, and records limitations. Progress means new evidence, newly seen files, or questions newly answered or scoped.
- **finalize_exploration.** One last model call writes the summary and findings, validated against the evidence. If it fails, the validated answers become the findings. The report also lists relevant files, relationships (dependency, call and reference evidence), unanswered questions, limitations, warnings, the termination reason, budget usage, all evidence and the full history.

LangGraph state holds the serializable workflow data: the objective, interpretation, plan, routing, termination and report. Services and the mutable investigation records live in a per-mission `Runtime`, so nothing that holds file handles or clients ends up in checkpoints. The recursion limit is derived from `max_iterations`.

### Tools (`tools.py`)

`ToolRegistry` maps names to `Tool(name, description, args_model, handler, needs)`.
- **Definitions.** `definitions()` is built from the Pydantic schemas plus live availability: `needs="search"` checks the ripgrep engine; `needs="structure"` checks Tree-sitter, index errors and the index budget.
- **No hard-coded workflow.** Nothing maps missions to tools; adding a tool means adding a `Tool` entry.

One `Session` per mission holds:
- **Inventory.** The Phase 1 inventory, used as it is.
- **Retrieval.** One `RetrievalService`. Each call gets a fresh Phase 2 `Budget` whose deadline is clamped to the mission deadline.
- **Structure.** One lazily built `CodeIndex` over the scoped inventory. It is limited to `index_max_files`, its timeout is the smaller of the remaining index budget and the remaining mission time, and after a scope change it is updated incrementally.
- **Scope enforcement.**
  - Tool-level filters are intersected with the scope's file set, and the result is passed as an explicit `FileFilter(paths=...)`, so a tool can narrow the scope but never widen it.
  - Paths are normalized and checked before every excerpt or structural lookup.
  - Results from structural lookups are filtered back to the scope.

Evidence is stored as `EvidenceItem` records. Verification and confidence keep their Phase 2/3 meanings:

| kind | verification | confidence |
|---|---|---|
| `excerpt` | Phase 2 excerpt verification (`verified`, `stale`, ...) | `verified` or the verification status |
| `text_match` | `matched` | `heuristic` |
| `symbol`, `outline` | `parsed` | `syntactic` |
| `reference`, `call` | `parsed` | Phase 3 link confidence (`same_file`, `import_linked`, `reexport_linked` = one hop through an imported file or directory, `name_only`) |
| `dependency` | `parsed` | the resolution method (e.g. `python_module_path`) |

### Model client (`llm.py`)

`LLMClient.complete(messages, stage, max_tokens, timeout)` is the only model boundary, and it is injectable.
- **`OpenAIClient`.** Reads `BASE_URL`, `API_KEY` and `MODEL` from the nearest `.env` (environment variables win) and posts to `{BASE_URL}/chat/completions` with `max_completion_tokens` and `response_format: json_object`, using only the standard library.
- **`ScriptedLLM`.** Drives every test, with replies that may be callables reading the actual prompt.
- **Budget checks before each call.** The runtime estimates prompt tokens plus `max_completion_tokens` against the token budget, checks the model-call budget (one call stays reserved for the final report), and clamps the timeout to the mission deadline.
- **Token accounting.** Uses provider-reported usage, or a chars/4 estimate when the provider reports none.

### Security

- Sensitive files are excluded at inventory time.
- `redact()` masks private keys, cloud and GitHub tokens, JWTs and `secret|token|password|api_key = value` assignments. It runs on evidence text and again over every serialized prompt.
- Repository text reaches the model only as fenced data (`<<<untrusted repository content ... >>>`). The system prompt forbids following instructions found in it, and an injected instruction can at most pick a tool, which is still validated and scoped.
- No absolute paths are sent: the Phase 1 compact context and all tool output use repository-relative paths.
- Nothing is written to the repository. The structural index cache is disabled in exploration.

### Budgets (`ExplorationBudget`)

`max_iterations`, `max_tool_calls`, `max_model_calls`, `max_tokens`, `max_seconds`, `max_no_progress`, `max_model_failures`, `max_completion_tokens`, `model_timeout_seconds`, `index_max_files`, `index_timeout_seconds`, `max_questions`, `max_evidence`, `context_evidence_tokens`, `history_window`, `max_tool_result_items`.

## Sprint 5: specialized analysis (`analysis.py`)

- The six tools are registered by `default_tools()`. `git_history` declares `needs="git"`, so it shows as unavailable when the folder is not a git repository or git is not installed. Scout never installs git.
- **git safety:** `git --no-pager -c core.fsmonitor=false -c log.showSignature=false -c core.pager=cat -c diff.external=`, with `--no-textconv --no-ext-diff --relative`, `GIT_CONFIG_NOSYSTEM=1`, `GIT_OPTIONAL_LOCKS=0`, stdin closed and a timeout. Paths are validated against the scope, and a `--` separator keeps them from being read as options. Commit messages are redacted and labeled as untrusted.
- **Dependency audit scope:** a manifest counts when it lies inside the scope *or* is the project root of scoped files, so the root `requirements.txt` still governs `src/`.
- **Deliberate lists**, like the redaction patterns: `SECURITY_RULES`, environment-read patterns, and `LOOP_WORDS`/`BRANCH_WORDS`/`IO_WORDS` in `conventions.py`. There are no per-language rules.
- The compact tool schema now lists enum values for array items, because the model could not see the valid `security_scan` categories without them.
- A system-prompt rule tells the model to use a specialized tool when its description matches the question, before generic text search.

## Sprint 6: verification and reporting (inside `graph.py`)

- `collect_evidence` calls `_locate`, which sets `EvidenceItem.location` (`lines | file | directory | unread | repository | invalid`) and `source_hash`.
- `finalize_exploration` calls `_report`, which runs `_verify_finding` on each model finding (and on the answered-question fallback), then `_contradictions`, then categorization. Re-check results are cached per evidence id in `Runtime.rechecks`.
- `Finding.evidence_ids` may now be empty: such claims are kept and published as `unverified`. Previously they were rejected or dropped.
- New report keys: `verification`, `findings_by_category`, `contradictions`, and per finding `id`, `status`, `category`, `model_confidence`, `issues`, plus `location` and `source_check` on each evidence reference. `memory` appears when memory is on.
- `render_markdown(report)` renders from the JSON report. Untrusted text is collapsed to one line and `<`/`>` are escaped.
- Memory: `_load_memory` / `_save_memory`, one JSON file per repository (the name is a hash of the root path), at most 100 findings, written atomically, never inside the repository. Remembered evidence ids start with `m`.
- `security_scan` reports one item per sensitive file, and `architecture_map` cites a file in the first cycle, so their findings have concrete paths.
- Lists kept on purpose: a short English stoplist for term grounding, and negation words for polarity. Both are heuristics and documented as such.

## Sprint 7: integration and reliability

```
MCP client ──stdio──> mcp_server.ScoutMCP ─┐
LangChain tools / LangGraph node ──────────┼─> tools.Workspace (one per repo, lock, freshness, caches)
run_exploration(session=...) <─────────────┘        └─> Session (scope, search, lazy CodeIndex + disk cache)
```

- `Workspace.call(name, args)` runs one registry tool. `Workspace.explore(mission)` runs a full mission over the same warm session (`run_exploration(..., session=)`).
- `Session.refresh(state)` swaps in new Phase 1 state. The next `index()` calls `CodeIndex.update` with the new inventory: unchanged files are reused and removed ones dropped.
- `ScoutMCP` is protocol-independent: catalogue, allowlist, LRU of at most 8 workspaces, and error mapping. `build_server` wraps it in the MCP SDK's low-level `Server`, running blocking work in worker threads. Nothing but the protocol is written to stdout.
- Tool results for other agents are produced by `outcome_dict`: bounded, with `path`, `start_line`, `end_line`, `verification` and `confidence` on every evidence item.

## Extending

- **New tool:** write a Pydantic argument model and a `handler(session, args, provenance) -> ToolOutcome`, then add a `Tool(...)` to `default_tools()` or to a custom `ToolRegistry`. Use `Session.scoped_filter`, `check_path` and `retrieval_budget` to stay inside the scope and the deadline.
- **New model provider:** implement `LLMClient.complete`.
- **New language:** install a Tree-sitter grammar package. Detection and grammar discovery are dynamic.

## Known limitations

- Call and reference links are name-based, not type-resolved; the confidence labels say so.
- Token counts are estimates when the provider does not report usage.
- Duplicate detection is exact (canonical arguments). Near-duplicates, such as reordered patterns, show up only through no-progress detection.
- Redaction is pattern-based. It reduces leakage but cannot catch every secret format.
- Scope changes rebuild the scoped file set, and the index updates incrementally, but the update still costs time from the index budget.

## Generic structure engine: what changed

The curated per-language queries, export rules, resolvers and barrel lists were removed in favor of one engine. Visible differences:

| Before | Now |
|---|---|
| `EdgeKind` included `stdlib` | Standard libraries are `external` with `declared=False` |
| A package import targeted `__init__.py` / `index.ts` | It targets the directory; `dependents`/`linked` follow a directory import to the files that provide the imported names |
| `exported=False` for Python/Go/Rust names without visibility syntax | `exported=None` (unknown); `False` only for private modifiers or a leading `_` |
| Non-relative imports in languages without a resolver were `unresolved` | `external` when not found in the repository |
| `compact()["top_level_exports"]` / `omitted_exports` | `top_level_public` / `omitted_public` (everything not `exported=False`) |
| `grammars["used"][k]["query"]` | `grammars["used"][k]["queries"]`, a subset of `["synthesized", "tags.scm"]` |
| Resolution methods such as `python_module_path`, `js_relative` | `relative`, `anchored`, `workspace_package`, `path_search`, `declared_dependency`, `not_in_repository` |

The cache schema is now 2, so older caches are ignored with a warning and rebuilt.
