# Scout Explorer

Read-only, deterministic repository exploration, with no LLM calls.
- **Phase 1** (LangGraph): discovery and repository context.
- **Phase 2**: targeted ripgrep search plus bounded, verified excerpts through a reusable `RetrievalService`.

```
pip install -e .[dev]                         # deps: langgraph, pathspec (pytest for dev)
python -m scout <repo> "<objective>"          # compact context (LLM-safe) as JSON
python -m scout <repo> "<objective>" --full   # full internal context
    [--max-files N] [--timeout SECONDS] [--exclude 'pattern/' ...]
python -m scout.retrieval <repo> -e PATTERN [-e ...] [--regex] [--lang Python] [--context 3] [--full]
python -m pytest -q                           # Phase 2 integration tests need `rg` on PATH (skipped otherwise)
```

```python
from scout import run_phase1, Limits
state = run_phase1("path/to/repo", "How is auth handled?", Limits(max_files=20_000))
state["context"]["compact"]   # bounded summary for prompts
state["inventory"]            # shared source of truth for later phases
```

- Example output: [`examples/repository_context.compact.json`](examples/repository_context.compact.json). It comes from a small pnpm/Python monorepo with a deliberately malformed `packages/api/package.json`.
- Phase 2 examples: [`examples/retrieval_context.compact.json`](examples/retrieval_context.compact.json) and [`examples/retrieval_result.full.json`](examples/retrieval_result.full.json).
- Architecture, decisions and extension guide: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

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

Symbol queries come from the first available source:
- curated overlays (Python, JS/TS/TSX, Go, Rust, Java)
- otherwise the grammar's own `tags.scm`
- otherwise none

Imports in non-curated languages come from import-like syntax nodes and `require`-style calls. They are resolved by path (relative, then repo root, with or without extension), and anything else stays `unresolved`.
`IndexStats.grammars["used"]` shows each grammar's origin, version and query source. Language filters accept aliases (`py`, `ts`, `golang`).
