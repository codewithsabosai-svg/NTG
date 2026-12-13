# Scout Explorer

A read-only repository exploration agent, built in layers:
- **Phase 1** (LangGraph, deterministic): discovery and repository context.
- **Phase 2** (deterministic): targeted ripgrep search plus bounded, verified excerpts through a reusable `RetrievalService`.
- **Phase 3** (deterministic): Tree-sitter symbols, imports, dependencies, references and an incremental `CodeIndex`.
- **Sprint 4** (LangGraph + LLM): an autonomous Plan–Act–Observe–Replan investigation over Phases 1–3 (`scout.exploration`).

Phases 1–3 make no LLM calls. Only `scout.exploration` talks to a model.

```
pip install -e .[dev,structure,detect]
python -m scout <repo> "<objective>"          # Phase 1 compact context (LLM-safe) as JSON
python -m scout <repo> "<objective>" --full   # full internal context
    [--max-files N] [--timeout SECONDS] [--exclude 'pattern/' ...]
python -m scout.retrieval <repo> -e PATTERN [-e ...] [--regex] [--lang Python] [--context 3] [--full]
python -m scout.structure <repo> --symbol NAME | --refs NAME | --deps PATH | --outline PATH | --graph
python -m scout.exploration <repo> "<mission>" [--env-file .env] [--max-iterations N] [--max-tool-calls N]
    [--max-model-calls N] [--max-tokens N] [--max-seconds S] [--full]
python -m pytest -q                           # ripgrep tests need `rg` on PATH (skipped otherwise)
```

```python
from scout import run_phase1, Limits
state = run_phase1("path/to/repo", "How is auth handled?", Limits(max_files=20_000))
state["context"]["compact"]   # bounded summary for prompts
state["inventory"]            # shared source of truth for later phases

from scout.exploration import run_exploration, ExplorationBudget, OpenAIClient
report = run_exploration("path/to/repo", "How is auth handled?",
                         llm=OpenAIClient(),                             # BASE_URL / API_KEY / MODEL from .env
                         budget=ExplorationBudget(max_tool_calls=15), phase1=state)
report["status"], report["findings"], report["unanswered_questions"], report["termination"]
```

Architecture, decisions and extension guide: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Autonomous exploration (Sprint 4)

The model interprets the mission, plans, picks tools and judges evidence. Python validates and executes everything else.

**Model configuration.** Put `BASE_URL`, `API_KEY` and `MODEL` in a `.env` file. The client uses the nearest `.env` above the current folder, or above the project folder (e.g. `25-Baam/.env`); `--env-file` overrides that, and real environment variables win over the file.
The key is sent only to `BASE_URL`. Requests use `response_format: json_object`, and replies are validated with Pydantic, with one repair retry.

**Tools.** `list_files`, `search_text`, `read_excerpt`, `search_and_read`, `find_symbols`, `file_outline`, `find_references`, `find_dependencies`, `find_dependents`, `find_callers`, `find_callees`.
Each tool's description, argument schema and live availability are sent to the model on every decision.

**Guarantees enforced in Python, not by the model:**
- **Scope.** Every tool is clamped to the mission scope: searches, excerpts, reference searches and the structural index, which is built only over in-scope files.
- **Budgets.** Iterations, tool calls, model calls, tokens, wall clock and indexing time. The mission deadline bounds every model call, search and index build.
- **Completion.** A question counts as answered only if it cites evidence ids that exist. `complete=true` is rejected while a required question is still open. Findings without valid evidence are dropped and the drop is reported.
- **Repeats.** Duplicate actions are refused without running. The run stops after `max_no_progress` iterations that add no new evidence, files or answers.
- **Failures.** Model and tool failures are recorded, and the mission continues with partial results.
- **Secrets.** Sensitive files (`.env`, keys, ...) are never inventoried, and secret-looking values are redacted before any text reaches the model. Repository text is fenced and labelled as untrusted data.

**Termination reasons:** `questions_answered`, `budget_exhausted` (with the budget that ran out), `no_progress`, `no_tools_available`, `model_failure`, `unrecoverable_failure`.
Every report includes its findings, relevant files, relationships, unanswered questions, limitations, budget usage, evidence and history.

## Specialized analysis (Sprint 5)

Six more read-only tools let the agent go deeper. They sit in the same registry, follow the same scope and budget rules, and return evidence like every other tool (`scout/exploration/analysis.py`).

| Tool | What it reports | Built on |
|---|---|---|
| `audit_dependencies` | Lockfile presence; unpinned and ranged versions; declared but possibly unused packages; imported but undeclared packages | Phase 1 manifests (now with `dependency_specs`), Phase 3 import edges |
| `git_history` | Recent commits (hash, date, message, files) for a path or the scope, and the most-changed files | `git log`, run read-only with repository config hardened |
| `security_scan` | Hardcoded secrets, code/command/SQL injection, unsafe deserialization, disabled TLS checks, weak crypto, XSS sinks, debug flags; sensitive files present but never read | ripgrep with a fixed rule set (`SECURITY_RULES`) |
| `performance_hotspots` | Functions with I/O-like calls inside loops, deep loop nesting, many branches, great length | Tree-sitter metrics (`scout/structure/metrics.py`), by naming convention |
| `analyze_config` | Config files and their key names (never values); environment variables read in code but missing from every config/example file | stdlib JSON/TOML/INI parsers, ripgrep |
| `architecture_map` | Module-level import graph, cross-module edges, module and file import cycles, most depended-on files | Phase 3 dependency edges |

Every result is a static signal. Nothing is executed, profiled or fetched from the network, and no vulnerability database is consulted. Secrets are redacted, and commit author names and emails are never reported.

## Verification and reports (Sprint 6)

Every finding is checked by Python before it is published. The model's word is never enough.

- **Source location:** when evidence is collected, its path and line range must exist in the repository, and a hash of the cited lines is stored. When the report is written, every cited item is re-read: `verified` (same lines), `changed`, `missing` or `invalid`.
- **Status:** a finding is `verified` only if at least one cited item still verifies at a concrete source path (with a line range where the evidence has one), the statement shares terms with that evidence, and every repository file it names is covered by its evidence. Everything else is kept and marked **`unverified`**, with its `issues`. Nothing is silently dropped.
- **Confidence** is derived, not taken from the model: `high` needs strong evidence (a verified excerpt, parsed structure, a git commit); scanner-style signals give `medium`; unverified gives `low`. The model's own value is kept as `model_confidence` and can only lower the result.
- **Contradictions** (heuristic): absence claims about files that exist ("no requirements.txt"), and findings of opposite polarity about the same things. The weaker side is marked `contradicted`, and the pair is listed in `contradictions`.
- **Categories** come from the tool that produced the evidence (security, dependencies, performance, configuration, architecture, history), falling back to the model's category, then `code`. They are listed in `findings_by_category`.
- **Reports:** JSON (default) or `--format markdown`, to stdout or `--output FILE` (refused inside the repository).
- **Memory:** verified findings and their source hashes are stored outside the repository (default `%LOCALAPPDATA%/scout/memory`, or `--memory-dir`; turn off with `--no-memory`). A later mission on the same repository gets them back as `memory` evidence and `prior_findings`, but only while the cited lines still hash the same; stale ones are ignored and reported. With `run_exploration(...)`, memory is used only if `memory_dir=` is passed.

## Using Scout from other agents (Sprint 7)

**MCP server** (`pip install .[mcp,structure]`):

```
python -m scout.exploration.mcp_server --allow <folder-with-repos> [--memory-dir DIR] [--env-file .env]
```

Example client configuration (Claude Code / any MCP client):

```json
{"mcpServers": {"scout": {"command": "python",
  "args": ["-m", "scout.exploration.mcp_server", "--allow", "/path/to/repos"]}}}
```

It exposes every registry tool (each takes `repo` plus its own arguments), `scout_overview` and `scout_explore` (a full mission returning the verified JSON or Markdown report; it uses the model in `.env`). Every tool is marked read-only. Only repositories inside an `--allow` folder can be opened.

**LangChain / LangGraph:**

```python
from scout.exploration.integrations import langchain_tools, scout_node
tools = langchain_tools("/path/to/repo")          # StructuredTools: scout_find_symbols, scout_security_scan, ...
graph.add_node("scout", scout_node())             # reads state["repo"], state["mission"]; writes state["scout_report"]
```

**Workspaces** (`scout.exploration.tools.Workspace`) sit behind all of these. Each one keeps a repository warm between calls:
- **Caching:** discovery, the search service and the structural index stay in memory. The index is also cached on disk in the per-user cache folder, never in the repository, so a new process re-parses nothing that hasn't changed.
- **Freshness:** before a call, if the last check is older than `freshness_seconds` (default 2), the inventory is rebuilt and compared by path, size and mtime. Changed and deleted files are picked up, and the index updates incrementally.
- **Failure handling:**
  - Every call gets its own time budget and an empty scope.
  - Expected failures (bad arguments, outside the scope, unknown ids) come back as `rejected`/`failed` results.
  - A failed index build is retried on the next call.
  - An unexpected error makes the MCP server drop that workspace and rebuild it next time. The server itself keeps running.
  - The model client retries timeouts, resets, 429 and 5xx up to twice with backoff, inside the call's timeout. Refused connections and bad requests fail at once.

**Real-repository tests** (opt-in): `SCOUT_REAL_REPOS="<repo1>;<repo2>" pytest tests/test_real_repos.py` runs every tool on each repository. Adding `SCOUT_REAL_LLM=1` also runs real missions and checks budgets, report quality and that the repository is unchanged.

## Language detection and grammars (no hand-written language tables)

Detection is layered. Each file records the method that decided it (`evidence.method`):

1. `filename_match` / `extension_map`: Pygments lexer metadata (~600 languages).
2. `manifest_rule`: known manifests (`go.mod`, ...) beat an extension guess.
3. `content_score`: ambiguous patterns (`.h`, `.m`, ...) are scored with Pygments `analyse_text`.
4. `content_classifier:<score>`: Magika, when installed (`pip install .[detect]`). Used for extensionless or still-ambiguous files.
5. `shebang`: the interpreter is looked up in Pygments aliases.
6. `repo_context`: a tie goes to the candidate most common in the repo.

If no layer decides, the file is reported as unknown together with its candidates. It is never guessed.
`Limits(content_classifier=False)` turns Magika off.

Structure (`scout.structure`) discovers grammars at runtime from any installed `tree-sitter-*` package and from `tree-sitter-language-pack`. Grammars load lazily, only for languages present in the repo.

There is one extraction engine and no per-language code. For each grammar, Scout reads the node kinds it declares and keeps the ones whose names follow tree-sitter's naming conventions (`*_definition`, `*_declaration`, `call_expression`, `import_statement`, ...; the vocabulary is in `scout/structure/conventions.py`). Fields such as `name`, `receiver`, `type`, `source` and `alias` are then read from the matched nodes. The grammar's own `tags.scm`, when shipped, fills any definitions and calls the conventions miss.

- Kinds come from the name word: `function`, `method`, `class`, `struct`, `interface`, `trait`, `enum`, `module`, `type`. A function inside a class-like container, or inside an `impl`/`extension` scope, is a method qualified by that type.
- `exported` is read from syntax only: inside an `export` node gives `True`; `public`/`pub` modifiers give `True`; `private` modifiers, or a leading `_`, give `False`; anything else gives `None` (unknown: Python and Go public names, Rust items without `pub`).
- Import resolution is one algorithm, used for every language. Relative paths (`./x`, `.x`), anchored paths (`crate::`), workspace packages named in manifests, and path search (importer's folders first, then repo-wide by suffix) resolve to a file **or a directory**. Anything not found in the repository is `external`, with `declared` telling whether a manifest lists it. There is no standard-library list, so `os`, `fmt` and `java.util` are external and undeclared. A relative import that does not exist is `unresolved`, and no target is ever guessed.

`IndexStats.grammars["used"]` shows each grammar's origin, version and query source. Language filters accept aliases (`py`, `ts`, `golang`).
