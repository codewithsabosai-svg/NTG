"""Scout inside other agents: LangChain tools and a LangGraph node, both over a warm Workspace."""
from __future__ import annotations

import json
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from .schemas import ExplorationBudget
from .tools import ToolRegistry, Workspace


class ExploreArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mission: str = Field(min_length=3, max_length=2000, description="what to investigate")
    format: Literal["json", "markdown"] = "json"


def langchain_tools(repo: str | Workspace, include_explore: bool = True, llm=None,
                    budget: ExplorationBudget | None = None, registry: ToolRegistry | None = None) -> list:
    """Every registry tool as a LangChain StructuredTool named scout_<tool>, bound to one repository."""
    from langchain_core.tools import StructuredTool
    ws = repo if isinstance(repo, Workspace) else Workspace(repo)
    reg = registry or ToolRegistry()

    def runner(name: str) -> Callable[..., str]:
        return lambda **kw: json.dumps(ws.call(name, kw, reg), ensure_ascii=False, default=str)

    tools = [StructuredTool.from_function(func=runner(t.name), name=f"scout_{t.name}", description=t.description,
                                          args_schema=t.args_model) for t in reg.tools.values()]
    if include_explore:
        def explore(mission: str, format: str = "json") -> str:
            from .graph import render_markdown
            r = ws.explore(mission, llm=llm, budget=budget)
            r = {k: v for k, v in r.items() if k not in ("evidence", "history", "model_calls")}
            return render_markdown(r) if format == "markdown" else json.dumps(r, ensure_ascii=False, default=str)
        tools.append(StructuredTool.from_function(func=explore, name="scout_explore", args_schema=ExploreArgs,
                                                  description="Full read-only investigation with a verified report."))
    return tools


def scout_node(repo_key: str = "repo", mission_key: str = "mission", output_key: str = "scout_report",
               llm=None, budget: ExplorationBudget | None = None, memory_dir: str | None = None) -> Callable:
    """A LangGraph node: reads state[repo_key] and state[mission_key], writes the report to state[output_key].
    Workspaces are cached per repository for the life of the node."""
    cache: dict[str, Workspace] = {}

    def node(state: dict[str, Any]) -> dict[str, Any]:
        repo = state[repo_key]
        ws = cache.get(repo) or cache.setdefault(repo, Workspace(repo))
        return {output_key: ws.explore(state[mission_key], llm=llm, budget=budget, memory_dir=memory_dir)}

    return node
