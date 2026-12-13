"""CLI: python -m scout.exploration <repo> "<mission>" [--format json|markdown] [--output FILE] [--no-memory] ..."""
from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

from .graph import default_memory_dir, render_markdown, run_exploration
from .llm import OpenAIClient
from .schemas import ExplorationBudget


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scout.exploration",
                                 description="Autonomous, read-only repository investigation.")
    ap.add_argument("repo")
    ap.add_argument("mission")
    ap.add_argument("--env-file", default=None,
                    help="file with BASE_URL / API_KEY / MODEL; default: nearest .env above the current folder")
    ap.add_argument("--max-iterations", type=int), ap.add_argument("--max-tool-calls", type=int)
    ap.add_argument("--max-model-calls", type=int), ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--full", action="store_true", help="include evidence, history and model-call log (JSON)")
    ap.add_argument("--format", choices=("json", "markdown"), default="json")
    ap.add_argument("--output", help="write the report to this file (must be outside the repository)")
    ap.add_argument("--memory-dir", default=None, help=f"reusable findings store; default: {default_memory_dir()}")
    ap.add_argument("--no-memory", action="store_true", help="neither read nor store remembered findings")
    a = ap.parse_args(argv)

    try:
        llm = OpenAIClient(a.env_file)
    except ValueError as e:
        print(f"LLM not configured: {e}", file=sys.stderr)
        return 2

    budget = ExplorationBudget()
    for k in ("max_iterations", "max_tool_calls", "max_model_calls", "max_tokens", "max_seconds"):
        if getattr(a, k) is not None:
            setattr(budget, k, getattr(a, k))
    out_path = Path(a.output).resolve() if a.output else None
    repo = Path(a.repo).resolve()
    if out_path and (out_path == repo or repo in out_path.parents):
        print("refusing to write the report inside the repository (Scout is read-only)", file=sys.stderr)
        return 2
    report = run_exploration(a.repo, a.mission, llm=llm, budget=budget,
                             memory_dir=None if a.no_memory else (a.memory_dir or default_memory_dir()))
    if a.format == "markdown":
        text = render_markdown(report)
    else:
        shown = report if a.full else {k: v for k, v in report.items() if k not in ("evidence", "history", "model_calls")}
        text = json.dumps(shown, indent=2, ensure_ascii=False)
    if out_path:
        out_path.write_text(text + "\n", "utf-8")
    else:
        sys.stdout.write(text + "\n")
    return 0 if report.get("status") == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
