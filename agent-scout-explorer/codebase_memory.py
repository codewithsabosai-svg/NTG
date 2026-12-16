"""Persistent codebase intelligence through codebase-memory-mcp (https://github.com/DeusData/codebase-memory-mcp).

The server indexes a repository into a knowledge graph (functions, classes, calls, imports, tests, routes,
...) kept in its own store under the user's cache folder, so an index survives across sessions and agents:
index once, then search, trace call paths, read snippets, ask architecture questions or run Cypher later.
It also stores an Architecture Decision Record (ADR) per project, a place for agents to persist insights.
The indexed repository itself is not written to.

This module is an MCP client (Python `mcp` SDK, stdio). One server session stays open per CodebaseMemory,
on a background event loop, behind a synchronous API. Tools are asked for JSON; the server's compact
{"cols": [...], "rows": [[...]]} tables are returned as lists of dicts.

    with CodebaseMemory() as mem:
        project = mem.index("path/to/repo")["project"]
        mem.search(project, "parse config")
        mem.trace(project, "load_config", direction="inbound")
"""
from __future__ import annotations

import json
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterable, Literal

from anyio.from_thread import start_blocking_portal
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class CodebaseMemoryError(RuntimeError):
    """Server missing or failed, or a tool reported an error. For an ambiguous name, suggestions holds the
    candidates (qualified_name, file_path, ...): pass one qualified_name instead."""

    def __init__(self, message: str, suggestions: list[dict] | None = None):
        super().__init__(message)
        self.suggestions = suggestions or []


@asynccontextmanager
async def _session(params: StdioServerParameters):
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


def _tables(obj: Any) -> Any:
    """Normalize the server's compact tables, recursively:
    {"cols"|"columns": [...], "rows": [[...]]}          -> {"rows": [{col: value}]}
    {"cols": [...], "groups": [{"qn_prefix", "file", "rows"}]} -> {"rows": [{col: value, "qn", "file"}]}
    (grouped rows share a qualified-name prefix; each row gets its full qn back, so every result is flat)."""
    if isinstance(obj, list):
        return [_tables(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    cols = obj.get("cols") or obj.get("columns")
    out = {k: _tables(v) for k, v in obj.items() if k not in ("cols", "columns", "rows", "groups", "qn_rule")}
    if cols and isinstance(obj.get("rows"), list):
        out["rows"] = [dict(zip(cols, r)) if isinstance(r, list) else r for r in obj["rows"]]
    elif cols and isinstance(obj.get("groups"), list):
        out["rows"] = []
        for g in obj["groups"]:
            extra = {k: v for k, v in g.items() if k != "rows"}
            prefix = g.get("qn_prefix", "")
            for r in g.get("rows", []):
                row = dict(zip(cols, r)) | extra
                if "name" in row and "qn" not in row:
                    row["qn"] = f"{prefix}.{row['name']}" if prefix else row["name"]
                out["rows"].append(row)
    else:  # not a table: keep everything
        out |= {k: _tables(obj[k]) for k in ("cols", "columns", "rows", "groups", "qn_rule") if k in obj}
    return out


class CodebaseMemory:
    def __init__(self, command: str = "codebase-memory-mcp", *, timeout: float = 120.0):
        exe = shutil.which(command)
        if not exe:
            raise CodebaseMemoryError(f"{command} not found: npm install -g codebase-memory-mcp")
        self.timeout = timeout
        self._portal_cm = start_blocking_portal()
        self._portal = self._portal_cm.__enter__()
        try:
            self._session_cm = self._portal.wrap_async_context_manager(_session(StdioServerParameters(command=exe)))
            self._session = self._session_cm.__enter__()
            tools = self._portal.call(self._session.list_tools).tools
        except BaseException as e:
            self._portal_cm.__exit__(None, None, None)
            raise CodebaseMemoryError(f"cannot start {command}: {e}") from e
        schema = lambda t: getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {}
        self.tools = {t.name: schema(t).get("properties", {}) for t in tools}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        if self._portal_cm is None:
            return
        try:
            self._session_cm.__exit__(None, None, None)
        finally:
            self._portal_cm.__exit__(None, None, None)
            self._portal_cm = None

    # ---------- generic ----------
    def call(self, tool: str, timeout: float | None = None, **args) -> Any:
        """Call any server tool. None-valued args are dropped; JSON is requested where the tool offers it."""
        if tool not in self.tools:
            raise CodebaseMemoryError(f"unknown tool {tool!r}; available: {sorted(self.tools)}")
        args = {k: v for k, v in args.items() if v is not None}
        if "format" in self.tools[tool]:
            args.setdefault("format", "json")
        res = self._portal.call(lambda: self._session.call_tool(tool, args, read_timeout_seconds=timeout or self.timeout))
        text = "\n".join(getattr(c, "text", "") for c in res.content or [])
        if getattr(res, "is_error", None) or getattr(res, "isError", None):
            raise CodebaseMemoryError(f"{tool}: {text.strip()[:2000]}")
        structured = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
        if structured is None:
            try:
                structured = json.loads(text)
            except ValueError:
                return text  # tool without JSON output
        # A name shared by several symbols is not flagged as an error by the server: surface it as one.
        if isinstance(structured, dict) and structured.get("status") == "ambiguous":
            sugg = structured.get("suggestions") or []
            raise CodebaseMemoryError(f"{tool}: {structured.get('message', 'ambiguous name')} "
                                      f"Candidates: {[x.get('qualified_name') for x in sugg]}", sugg)
        return _tables(structured)

    # ---------- projects ----------
    def index(self, repo_path: str | Path, *, mode: Literal["full", "moderate", "fast"] | None = None,
              timeout: float = 3600.0) -> dict:
        """(Re)index a repository; returns counts and the server's project name under "project"."""
        path = Path(repo_path).resolve()
        if not path.is_dir():
            raise CodebaseMemoryError(f"not a directory: {path}")
        return self.call("index_repository", timeout=timeout, repo_path=path.as_posix(), mode=mode)

    def projects(self) -> list[dict]:
        """Every indexed project: name, root_path, branch (all pages)."""
        out, offset = [], 0
        while True:
            page = self.call("list_projects", limit=200, offset=offset)
            out += page.get("projects", [])
            if not page.get("has_more"):
                return out
            offset = page.get("next_offset", offset + 200)

    def project_for(self, repo_path: str | Path) -> str | None:
        """Name of the indexed project rooted at repo_path, or None if it was never indexed."""
        want = Path(repo_path).resolve()
        for p in self.projects():
            root = str(p.get("root_path", "")).strip('"')
            if root and Path(root).resolve() == want:
                return p["name"]
        return None

    def status(self, project: str) -> dict:
        return self.call("index_status", project=project)

    def delete(self, project: str) -> Any:
        return self.call("delete_project", project=project)

    # ---------- retrieval ----------
    def architecture(self, project: str, aspects: Iterable[str] | None = None, path: str | None = None) -> dict:
        """Counts, languages, packages, entry points; aspects adds e.g. structure, dependencies, hotspots,
        layers, clusters, cycles, routes, boundaries, file_tree, or "all"."""
        return self.call("get_architecture", project=project, aspects=list(aspects) if aspects else None, path=path)

    def search(self, project: str, query: str | None = None, *, name_pattern: str | None = None,
               label: str | None = None, file_pattern: str | None = None, semantic: bool = False,
               limit: int = 20) -> list[dict]:
        """Symbols by BM25 text query (or semantic query), and/or regex name pattern, label (Function, Class,
        Method, ...) and file pattern. Rows always carry qn (qualified name), label, file and lines."""
        res = self.call("search_graph", project=project, limit=limit, label=label, name_pattern=name_pattern,
                        file_pattern=file_pattern, **({"semantic_query": query} if semantic else {"query": query}))
        return res.get("rows", [])

    def trace(self, project: str, function: str, *, direction: Literal["inbound", "outbound", "both"] = "both",
              depth: int = 3, mode: Literal["calls", "data_flow", "cross_service"] = "calls",
              include_tests: bool = False) -> dict:
        """Callers (inbound) and/or callees (outbound) of a function, hop by hop."""
        return self.call("trace_path", project=project, function_name=function, direction=direction, depth=depth,
                         mode=mode, include_tests=include_tests)

    def snippet(self, project: str, qualified_name: str, *, max_lines: int | None = None) -> dict:
        """Source of a symbol (a short name works when unambiguous), with caller/callee counts."""
        return self.call("get_code_snippet", project=project, qualified_name=qualified_name, max_lines=max_lines)

    def outline(self, project: str, file_path: str) -> dict:
        """Declarations of one repository-relative file, in source order."""
        return self.call("get_file_outline", project=project, file_path=file_path)

    def search_code(self, project: str, pattern: str, *, regex: bool = False, file_pattern: str | None = None,
                    limit: int = 20) -> dict:
        """Text search ranked by the graph (which symbol each hit sits in)."""
        return self.call("search_code", project=project, pattern=pattern, regex=regex, file_pattern=file_pattern,
                         limit=limit)

    def query(self, project: str, cypher: str, max_rows: int = 200) -> dict:
        """Read-only Cypher over the graph, e.g. MATCH (f:Function)-[:CALLS]->(g) RETURN f.name, g.name."""
        return self.call("query_graph", project=project, query=cypher, max_rows=max_rows)

    def changes(self, project: str, *, base_branch: str | None = None, since: str | None = None, depth: int = 2) -> dict:
        """Files changed in git (working tree, or since a branch/commit) and the symbols they impact."""
        return self.call("detect_changes", project=project, base_branch=base_branch, since=since, depth=depth)

    # ---------- persistent notes ----------
    def adr(self, project: str) -> Any:
        """Read the project's Architecture Decision Record."""
        return self.call("manage_adr", project=project, mode="get")

    def update_adr(self, project: str, content: str) -> Any:
        """Replace the project's ADR: persists across sessions for any agent using this server."""
        return self.call("manage_adr", project=project, mode="update", content=content)
