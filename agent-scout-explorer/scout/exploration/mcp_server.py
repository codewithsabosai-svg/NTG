"""Scout as an MCP server (stdio): every registry tool, plus repository overview and full missions.

    python -m scout.exploration.mcp_server --allow <folder> [--allow <folder> ...]

Only repositories inside an --allow folder can be opened (default: the current folder). Workspaces stay
warm between calls (discovery, search, index, on-disk index cache) and are refreshed when files change.
All tools are read-only; scout_explore also calls the configured model (BASE_URL/API_KEY/MODEL from .env).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .schemas import ExplorationBudget
from .tools import ToolError, ToolRegistry, Workspace

EXPLORE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["repo", "mission"], "properties": {
    "repo": {"type": "string", "description": "repository folder (inside an allowed root)"},
    "mission": {"type": "string", "minLength": 3, "maxLength": 2000},
    "format": {"type": "string", "enum": ["json", "markdown"], "default": "json"},
    "max_seconds": {"type": "number", "minimum": 10, "maximum": 900, "default": 300},
    "max_tool_calls": {"type": "integer", "minimum": 1, "maximum": 60, "default": 20}}}
REPO_PROP = {"type": "string", "description": "repository folder (inside an allowed root)"}


class ScoutMCP:
    """Protocol-independent core: tool catalogue, repository allowlist, workspace cache, error mapping."""

    def __init__(self, allow: list[str], freshness_seconds: float = 2.0, cache_dir: str | None = None,
                 max_workspaces: int = 8, memory_dir: str | None = None, env_file: str | None = None,
                 llm=None, registry: ToolRegistry | None = None):
        self.allow = [Path(a).resolve(strict=True) for a in allow]
        self.freshness_seconds, self.cache_dir, self.max_workspaces = freshness_seconds, cache_dir, max_workspaces
        self.memory_dir, self.env_file, self._llm = memory_dir, env_file, llm
        self.registry = registry or ToolRegistry()
        self.workspaces: OrderedDict[Path, Workspace] = OrderedDict()

    # ---------- catalogue ----------
    def tool_specs(self) -> list[dict[str, Any]]:
        specs = [{"name": "scout_overview", "description": "Repository overview from discovery: layout, languages, "
                  "manifests, frameworks, plus workspace/index status.",
                  "schema": {"type": "object", "additionalProperties": False, "required": ["repo"],
                             "properties": {"repo": REPO_PROP}}, "open_world": False}]
        for t in self.registry.tools.values():
            schema = t.args_model.model_json_schema()
            schema = {**schema, "properties": {"repo": REPO_PROP, **schema.get("properties", {})},
                      "required": ["repo", *schema.get("required", [])]}
            schema.pop("title", None)
            specs.append({"name": t.name, "description": t.description, "schema": schema, "open_world": False})
        specs.append({"name": "scout_explore", "description": "Run a full autonomous, read-only investigation "
                      "(plan, tools, evidence) and return a verified report. Uses the configured model.",
                      "schema": EXPLORE_SCHEMA, "open_world": True})
        return specs

    # ---------- repositories ----------
    def workspace(self, repo: str) -> Workspace:
        if not isinstance(repo, str) or not repo.strip():
            raise ToolError("repo is required")
        try:
            root = Path(repo).expanduser().resolve(strict=True)
        except OSError:
            raise ToolError(f"repository not found: {repo}") from None
        if not any(root == a or a in root.parents for a in self.allow):
            raise ToolError("repository is outside the allowed roots of this server")
        ws = self.workspaces.get(root)
        if ws is None:
            ws = Workspace(str(root), freshness_seconds=self.freshness_seconds, cache_dir=self.cache_dir)
            self.workspaces[root] = ws
            while len(self.workspaces) > self.max_workspaces:
                self.workspaces.popitem(last=False)
        self.workspaces.move_to_end(root)
        return ws

    def drop(self, repo: str) -> None:
        try:
            self.workspaces.pop(Path(repo).resolve(), None)
        except (OSError, TypeError):
            pass

    def llm(self):
        if self._llm is None:
            from .llm import OpenAIClient
            try:
                self._llm = OpenAIClient(self.env_file)
            except ValueError as e:
                raise ToolError(f"model not configured: {e}") from None
        return self._llm

    # ---------- calls ----------
    def call(self, name: str, args: dict[str, Any]) -> tuple[Any, bool]:
        """(result, is_error). Expected failures are results; unexpected ones drop the workspace and are
        reported as errors, so the next call starts clean."""
        args = dict(args or {})
        repo = args.pop("repo", None)
        try:
            ws = self.workspace(repo)
            if name == "scout_overview":
                ws.ensure_fresh()
                return {"overview": (ws.state.get("context") or {}).get("compact"), "workspace": ws.stats()}, False
            if name == "scout_explore":
                from .graph import render_markdown
                budget = ExplorationBudget(max_seconds=float(args.get("max_seconds", 300)),
                                           max_tool_calls=int(args.get("max_tool_calls", 20)))
                report = ws.explore(str(args.get("mission", "")), llm=self.llm(), budget=budget,
                                    memory_dir=self.memory_dir)
                report = {k: v for k, v in report.items() if k not in ("evidence", "history", "model_calls")}
                return (render_markdown(report) if args.get("format") == "markdown" else report), \
                    report.get("status") == "failed"
            if name not in self.registry.tools:
                raise ToolError(f"unknown tool {name!r}")
            out = ws.call(name, args, self.registry)
            return out, out["status"] in ("failed", "rejected")
        except ToolError as e:
            return {"status": "failed", "error": str(e)}, True
        except Exception as e:   # defect or broken environment: never kill the server
            self.drop(repo)
            return {"status": "failed", "error": f"internal error: {type(e).__name__}: {e}"[:400],
                    "note": "workspace reset; retry the call"}, True


def build_server(scout: ScoutMCP):
    import anyio
    from mcp import types
    from mcp.server.lowlevel import Server

    tools = [types.Tool(name=s["name"], description=s["description"], inputSchema=s["schema"],
                        annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False,
                                                          idempotentHint=not s["open_world"],
                                                          openWorldHint=s["open_world"]))
             for s in scout.tool_specs()]

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=tools)

    async def on_call_tool(ctx, params):
        result, is_error = await anyio.to_thread.run_sync(scout.call, params.name, params.arguments or {})
        text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
        return types.CallToolResult(content=[types.TextContent(text=text)], isError=is_error)

    return Server("scout", version="0.7.0", instructions="Read-only repository exploration. Pass repo as a "
                  "folder path inside the server's allowed roots.", on_list_tools=on_list_tools,
                  on_call_tool=on_call_tool)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scout.exploration.mcp_server")
    ap.add_argument("--allow", action="append", help="folder whose repositories may be opened (repeatable)")
    ap.add_argument("--freshness-seconds", type=float, default=2.0)
    ap.add_argument("--cache-dir", default=None, help="index cache folder (default: per-user cache)")
    ap.add_argument("--memory-dir", default=None, help="enable reusable findings for scout_explore")
    ap.add_argument("--env-file", default=None, help="model settings for scout_explore")
    a = ap.parse_args(argv)
    try:
        scout = ScoutMCP(a.allow or ["."], a.freshness_seconds, a.cache_dir, memory_dir=a.memory_dir,
                         env_file=a.env_file)
    except OSError as e:
        print(f"invalid --allow folder: {e}", file=sys.stderr)
        return 2
    server = build_server(scout)

    import anyio
    from mcp.server.stdio import stdio_server

    async def run():
        async with stdio_server() as (r, w):
            await server.run(r, w, server.create_initialization_options())

    anyio.run(run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
